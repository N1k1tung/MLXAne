import Foundation
import MLX
import MLXNN

final class DualDeviceLinear: Linear {
    let inputFeatures: Int
    let outputFeatures: Int
    let gpuRows: Int
    let aneRows: Int

    private let gpuWeightT: MLXArray
    private let gpuBias: MLXArray?

    private let aneWeightT: MLXArray
    private let aneBias: MLXArray?
    private let aneComputeDType: DType
    private let minPrefillTokens: Int
    private let synchronizeBranchesBeforeMerge: Bool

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
        gpuRows: Int,
        aneRows: Int,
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

        guard gpuRows > 0, aneRows > 0, gpuRows + aneRows == outputFeatures else {
            return nil
        }

        self.inputFeatures = inputFeatures
        self.outputFeatures = outputFeatures
        self.gpuRows = gpuRows
        self.aneRows = aneRows
        self.minPrefillTokens = max(2, minPrefillTokens)
        self.synchronizeBranchesBeforeMerge = synchronizeBranchesBeforeMerge
        self.aneComputeDType = Self.chooseAneComputeDType(weightDType: linear.weight.dtype)

        let gpuWeight = linear.weight[0 ..< gpuRows, 0 ..< inputFeatures, stream: .gpu]
        let aneWeight = linear.weight[gpuRows ..< outputFeatures, 0 ..< inputFeatures, stream: .ane]
            .asType(aneComputeDType, stream: .ane)

        self.gpuWeightT = contiguous(gpuWeight.transposed(stream: .gpu), stream: .gpu)
        self.aneWeightT = contiguous(
            aneWeight.transposed(stream: .ane),
            stream: .ane
        )

        if let bias = linear.bias {
            self.gpuBias = contiguous(bias[0 ..< gpuRows, stream: .gpu], stream: .gpu)
            self.aneBias = contiguous(
                bias[gpuRows ..< outputFeatures, stream: .ane].asType(aneComputeDType, stream: .ane),
                stream: .ane
            )
        } else {
            self.gpuBias = nil
            self.aneBias = nil
        }

        super.init(weight: linear.weight, bias: linear.bias)
    }

    override func callAsFunction(_ x: MLXArray) -> MLXArray {
        guard shouldUseDualPath(x) else {
            return super.callAsFunction(x)
        }

        let gpuMatmul = matmul(x, gpuWeightT, stream: .gpu)
        let gpuOut: MLXArray
        if let gpuBias {
            gpuOut = add(gpuMatmul, gpuBias, stream: .gpu)
        } else {
            gpuOut = gpuMatmul
        }

        let xAne = (x.dtype == aneComputeDType) ? x : x.asType(aneComputeDType, stream: .ane)
        let aneInput = contiguous(xAne, stream: .ane)
        let aneMatmul = matmul(aneInput, aneWeightT, stream: .ane)
        let aneOutRaw: MLXArray
        if let aneBias {
            aneOutRaw = add(aneMatmul, aneBias, stream: .ane)
        } else {
            aneOutRaw = aneMatmul
        }

        // Keep merge on GPU stream so dependency tracking is explicit and we
        // avoid eager host-side barriers by default.
        let aneOut = (aneOutRaw.dtype == gpuOut.dtype)
            ? contiguous(aneOutRaw, stream: .gpu)
            : aneOutRaw.asType(gpuOut.dtype, stream: .gpu)
        if synchronizeBranchesBeforeMerge {
            eval(aneOut)
        }
        return concatenated([gpuOut, aneOut], axis: -1, stream: .gpu)
    }
}
