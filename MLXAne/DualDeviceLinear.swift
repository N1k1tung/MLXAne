import Foundation
import MLX
import MLXNN

enum DualDeviceLinearSharding: String, Sendable {
    case allToSharded = "all-to-sharded"
    case shardedToAll = "sharded-to-all"
}

final class DualDeviceLinear: Linear {
    let inputFeatures: Int
    let outputFeatures: Int
    let sharding: DualDeviceLinearSharding
    let gpuShardFeatures: Int
    let aneShardFeatures: Int

    private let gpuWeightT: MLXArray
    private let aneWeightT: MLXArray

    private let gpuBias: MLXArray?
    private let aneBias: MLXArray?
    private let mergedBiasGPU: MLXArray?

    private let aneComputeDType: DType
    private let minPrefillTokens: Int
    private let synchronizeBranchesBeforeMerge: Bool

    // Keep async dual-device execution bounded so GPU command buffers do not
    // accumulate an unbounded number of ANE-dependent waits.
    private static let asyncCheckpointStride: UInt = 32
    private static let asyncCheckpointLock = UnfairLock()
    nonisolated(unsafe) private static var asyncCheckpointCounter = 0

    private let otherStream: StreamOrDevice = .ane

    private static func chooseAneComputeDType(weightDType: DType) -> DType {
        switch weightDType {
        case .float16, .float32:
            return weightDType
        case .bfloat16:
            return .float32
        default:
            return .float16
        }
    }

    private func shouldUseDualPath(_ x: MLXArray) -> Bool {
        guard x.ndim >= 2, x.dim(-1) == inputFeatures, x.dtype.isFloatingPoint else {
            return false
        }

        // Decode path uses single-token activations and is currently more
        // stable on the baseline path. Keep dual split for prefill.
        if x.dim(-2) < minPrefillTokens {
            return false
        }

        return true
    }

    init?(
        linear: Linear,
        sharding: DualDeviceLinearSharding,
        gpuShardFeatures: Int,
        aneShardFeatures: Int,
        minPrefillTokens: Int,
        synchronizeBranchesBeforeMerge: Bool
    ) {
        guard linear.weight.ndim == 2 else {
            return nil
        }

        let outputFeatures = linear.weight.dim(0)
        let inputFeatures = linear.weight.dim(1)

        guard outputFeatures > 0, inputFeatures > 0 else {
            return nil
        }

        self.inputFeatures = inputFeatures
        self.outputFeatures = outputFeatures
        self.sharding = sharding
        self.gpuShardFeatures = gpuShardFeatures
        self.aneShardFeatures = aneShardFeatures
        self.minPrefillTokens = max(2, minPrefillTokens)
        self.synchronizeBranchesBeforeMerge = synchronizeBranchesBeforeMerge
        self.aneComputeDType = Self.chooseAneComputeDType(weightDType: linear.weight.dtype)

        switch sharding {
        case .allToSharded:
            guard gpuShardFeatures > 0, aneShardFeatures > 0,
                gpuShardFeatures + aneShardFeatures == outputFeatures
            else {
                return nil
            }

            let gpuWeight = linear.weight[0 ..< gpuShardFeatures, 0 ..< inputFeatures, stream: .gpu]
            let aneWeight = linear.weight[
                gpuShardFeatures ..< outputFeatures, 0 ..< inputFeatures, stream: otherStream
            ].asType(aneComputeDType, stream: otherStream)

            self.gpuWeightT = contiguous(gpuWeight.transposed(stream: .gpu), stream: .gpu)
            self.aneWeightT = contiguous(aneWeight.transposed(stream: otherStream), stream: otherStream)

            if let bias = linear.bias {
                self.gpuBias = contiguous(bias[0 ..< gpuShardFeatures, stream: .gpu], stream: .gpu)
                self.aneBias = contiguous(
                    bias[gpuShardFeatures ..< outputFeatures, stream: otherStream]
                        .asType(aneComputeDType, stream: otherStream),
                    stream: otherStream
                )
            } else {
                self.gpuBias = nil
                self.aneBias = nil
            }
            self.mergedBiasGPU = nil

        case .shardedToAll:
            guard gpuShardFeatures > 0, aneShardFeatures > 0,
                gpuShardFeatures + aneShardFeatures == inputFeatures
            else {
                return nil
            }

            let gpuWeight = linear.weight[0 ..< outputFeatures, 0 ..< gpuShardFeatures, stream: .gpu]
            let aneWeight = linear.weight[
                0 ..< outputFeatures, gpuShardFeatures ..< inputFeatures, stream: otherStream
            ].asType(aneComputeDType, stream: otherStream)

            self.gpuWeightT = contiguous(gpuWeight.transposed(stream: .gpu), stream: .gpu)
            self.aneWeightT = contiguous(aneWeight.transposed(stream: otherStream), stream: otherStream)

            self.gpuBias = nil
            self.aneBias = nil
            if let bias = linear.bias {
                self.mergedBiasGPU = contiguous(bias[0 ..< outputFeatures, stream: .gpu], stream: .gpu)
            } else {
                self.mergedBiasGPU = nil
            }
        }

        super.init(weight: linear.weight, bias: linear.bias)
    }

    override func callAsFunction(_ x: MLXArray) -> MLXArray {
        guard shouldUseDualPath(x) else {
            return super.callAsFunction(x)
        }

        switch sharding {
        case .allToSharded:
            return forwardAllToSharded(x)
        case .shardedToAll:
            return forwardShardedToAll(x)
        }
    }

    private func moveToGPU(_ value: MLXArray, targetDType: DType) -> MLXArray {
        if value.dtype == targetDType {
            return contiguous(value, stream: .gpu)
        }
        return value.asType(targetDType, stream: .gpu)
    }

    private func shouldCheckpointBranchMerge() -> Bool {
        if synchronizeBranchesBeforeMerge {
            return true
        }
        return Self.asyncCheckpointLock.withLock {
            Self.asyncCheckpointCounter += 1
            if Self.asyncCheckpointCounter >= Self.asyncCheckpointStride {
                Self.asyncCheckpointCounter = 0
                return true
            }
            return false
        }
    }

    private func forwardAllToSharded(_ x: MLXArray) -> MLXArray {
        var gpuOut = matmul(x, gpuWeightT, stream: .gpu)
        if let gpuBias {
            gpuOut = add(gpuOut, gpuBias, stream: .gpu)
        }

        let xAne = (x.dtype == aneComputeDType) ? x : x.asType(aneComputeDType, stream: otherStream)
        let aneInput = contiguous(xAne, stream: otherStream)
        var aneOut = matmul(aneInput, aneWeightT, stream: otherStream)
        if let aneBias {
            aneOut = add(aneOut, aneBias, stream: otherStream)
        }

        let aneOutGPU = moveToGPU(aneOut, targetDType: gpuOut.dtype)
        if shouldCheckpointBranchMerge() {
            eval(aneOutGPU)
        }
        return concatenated([gpuOut, aneOutGPU], axis: -1, stream: .gpu)
    }

    private func forwardShardedToAll(_ x: MLXArray) -> MLXArray {
        let inputShards = x.split(indices: [gpuShardFeatures], axis: -1, stream: .gpu)
        guard inputShards.count == 2 else {
            return super.callAsFunction(x)
        }

        let gpuInput = contiguous(inputShards[0], stream: .gpu)
        let aneInputSource = inputShards[1]
        let aneInputTyped = (aneInputSource.dtype == aneComputeDType)
            ? aneInputSource
            : aneInputSource.asType(aneComputeDType, stream: otherStream)
        let aneInput = contiguous(aneInputTyped, stream: otherStream)

        let gpuPartial = matmul(gpuInput, gpuWeightT, stream: .gpu)
        let anePartialRaw = matmul(aneInput, aneWeightT, stream: otherStream)
        let anePartial = moveToGPU(anePartialRaw, targetDType: gpuPartial.dtype)
        if shouldCheckpointBranchMerge() {
            eval(anePartial)
        }

        var merged = add(gpuPartial, anePartial, stream: .gpu)
        if let mergedBiasGPU {
            merged = add(merged, mergedBiasGPU, stream: .gpu)
        }
        return merged
    }
}
