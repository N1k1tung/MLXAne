import Foundation
import MLX
import MLXNN

private func mlpAlignedDown(_ value: Int, align: Int) -> Int {
    guard align > 1 else {
        return value
    }
    return (value / align) * align
}

private func mlpSplitDimension(totalFeatures: Int, policy: DualDevicePolicy) -> (gpuShard: Int, aneShard: Int)? {
    let align = max(policy.splitAlign, 1)
    guard totalFeatures >= max(policy.minOutputFeatures, align * 2) else {
        return nil
    }

    let targetAneShard = Int(Double(totalFeatures) * policy.aneFraction)
    var aneShard = mlpAlignedDown(targetAneShard, align: align)
    if aneShard < align {
        aneShard = align
    }

    let maxAneShard = mlpAlignedDown(totalFeatures - align, align: align)
    if aneShard > maxAneShard {
        aneShard = maxAneShard
    }

    let gpuShard = totalFeatures - aneShard
    guard aneShard >= align, gpuShard >= align else {
        return nil
    }
    guard aneShard % align == 0, gpuShard % align == 0 else {
        return nil
    }
    return (gpuShard, aneShard)
}

// Keep SiLU on the compiled path so ANE can match CompiledSigmoidMultiply.
private let compiledSiluOnANE: @Sendable (MLXArray) -> MLXArray = {
    compile(shapeless: true) { x in
        multiply(x, sigmoid(x, stream: .ane), stream: .ane)
    }
}()

private let compiledSiluOnGPU: @Sendable (MLXArray) -> MLXArray = {
    compile(shapeless: true) { x in
        multiply(x, sigmoid(x, stream: .gpu), stream: .gpu)
    }
}()

@inline(__always)
private func compiledSilu(_ x: MLXArray, stream: StreamOrDevice) -> MLXArray {
    if stream == .gpu {
        return compiledSiluOnGPU(x)
    }
    return compiledSiluOnANE(x)
}

final class DualDeviceMLP: Module, UnaryLayer {
    @ModuleInfo(key: "gate_proj") var gate: DualDeviceLinear
    @ModuleInfo(key: "up_proj") var up: DualDeviceLinear
    @ModuleInfo(key: "down_proj") var down: DualDeviceLinear

    init?(
        gateLinear: Linear,
        upLinear: Linear,
        downLinear: Linear,
        policy: DualDevicePolicy
    ) {
        guard gateLinear.weight.ndim == 2, upLinear.weight.ndim == 2, downLinear.weight.ndim == 2 else {
            return nil
        }
        let inputFeatures = gateLinear.weight.dim(1)
        let hiddenFeatures = gateLinear.weight.dim(0)

        guard hiddenFeatures == upLinear.weight.dim(0),
            inputFeatures == upLinear.weight.dim(1),
            downLinear.weight.dim(1) == hiddenFeatures
        else {
            return nil
        }

        guard let split = mlpSplitDimension(totalFeatures: hiddenFeatures, policy: policy) else {
            return nil
        }

        guard let gateDual = DualDeviceLinear(
            linear: gateLinear,
            sharding: .allToSharded,
            gpuShardFeatures: split.gpuShard,
            aneShardFeatures: split.aneShard,
            minPrefillTokens: policy.minPrefillTokens,
            synchronizeBranchesBeforeMerge: policy.synchronizeBranchesBeforeMerge
        ) else {
            return nil
        }

        guard let upDual = DualDeviceLinear(
            linear: upLinear,
            sharding: .allToSharded,
            gpuShardFeatures: split.gpuShard,
            aneShardFeatures: split.aneShard,
            minPrefillTokens: policy.minPrefillTokens,
            synchronizeBranchesBeforeMerge: policy.synchronizeBranchesBeforeMerge
        ) else {
            return nil
        }

        guard let downDual = DualDeviceLinear(
            linear: downLinear,
            sharding: .shardedToAll,
            gpuShardFeatures: split.gpuShard,
            aneShardFeatures: split.aneShard,
            minPrefillTokens: policy.minPrefillTokens,
            synchronizeBranchesBeforeMerge: policy.synchronizeBranchesBeforeMerge
        ) else {
            return nil
        }

        _gate.wrappedValue = gateDual
        _up.wrappedValue = upDual
        _down.wrappedValue = downDual
        super.init()
    }

    func callAsFunction(_ x: MLXArray) -> MLXArray {
        guard let gateParts = gate.projectAllToShardedParts(x),
            let upParts = up.projectAllToShardedParts(x)
        else {
            return down(silu(gate(x)) * up(x))
        }

        let gpuActivated = silu(gateParts.gpu)
        let otherActivated = compiledSilu(gateParts.other, stream: gate.otherStream)
//        let otherSigmoid = sigmoid(gateParts.other, stream: gate.otherStream)
//        let otherActivated = multiply(gateParts.other, otherSigmoid, stream: gate.otherStream)

        let gpuHidden = multiply(gpuActivated, upParts.gpu, stream: .gpu)
        let otherHidden = multiply(otherActivated, upParts.other, stream: gate.otherStream)

        if let merged = down.projectShardedToAllFromParts(
            gpuInput: gpuHidden,
            otherInput: otherHidden
        ) {
            return merged
        }

        return down(silu(gate(x)) * up(x))
    }
}
