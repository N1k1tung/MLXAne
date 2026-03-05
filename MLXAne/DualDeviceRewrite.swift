import Foundation
import MLX
import MLXLMCommon
import MLXNN

struct DualDeviceRewriteResult: Sendable, CustomStringConvertible {
    var visited = 0
    var wrapped = 0
    var wrappedAllToSharded = 0
    var wrappedShardedToAll = 0
    var skippedQuantized = 0
    var skippedHead = 0
    var skippedNonHidden = 0
    var skippedNonMLP = 0
    var skippedSmall = 0
    var skippedInvalidShape = 0
    var skippedSplit = 0
    var skippedType = 0

    var description: String {
        [
            "visited=\(visited)",
            "wrapped=\(wrapped)",
            "wrappedAllToSharded=\(wrappedAllToSharded)",
            "wrappedShardedToAll=\(wrappedShardedToAll)",
            "skippedQuantized=\(skippedQuantized)",
            "skippedHead=\(skippedHead)",
            "skippedNonHidden=\(skippedNonHidden)",
            "skippedNonMLP=\(skippedNonMLP)",
            "skippedSmall=\(skippedSmall)",
            "skippedInvalidShape=\(skippedInvalidShape)",
            "skippedSplit=\(skippedSplit)",
            "skippedType=\(skippedType)",
        ].joined(separator: " ")
    }
}

private func alignedDown(_ value: Int, align: Int) -> Int {
    guard align > 1 else {
        return value
    }
    return (value / align) * align
}

private func splitDimension(totalFeatures: Int, policy: DualDevicePolicy) -> (gpuShard: Int, aneShard: Int)? {
    let align = max(policy.splitAlign, 1)
    guard totalFeatures >= max(policy.minOutputFeatures, align * 2) else {
        return nil
    }

    let targetAneShard = Int(Double(totalFeatures) * policy.aneFraction)
    var aneShard = alignedDown(targetAneShard, align: align)
    if aneShard < align {
        aneShard = align
    }

    let maxAneShard = alignedDown(totalFeatures - align, align: align)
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

private func keyPathComponents(_ key: String) -> [String] {
    key.split(separator: ".").map(String.init)
}

private func selectSharding(for keyComponents: [String], linear: Linear) -> DualDeviceLinearSharding {
    let lowered = keyComponents.map { $0.lowercased() }
    if let leaf = lowered.last {
        if leaf == "down_proj" || leaf == "down" || leaf == "w2" || leaf == "fc2" {
            return .shardedToAll
        }
        if leaf.contains("down") {
            return .shardedToAll
        }
    }

    let outputFeatures = linear.weight.dim(0)
    let inputFeatures = linear.weight.dim(1)
    if outputFeatures < inputFeatures {
        return .shardedToAll
    }
    return .allToSharded
}

func rewriteModelForDualDevice(model: any LanguageModel, policy: DualDevicePolicy) -> DualDeviceRewriteResult {
    var result = DualDeviceRewriteResult()

    let leaves = model.leafModules().flattened()
    var replacements = [(String, Module)]()

    for (key, module) in leaves {
        result.visited += 1
        let keyComponents = keyPathComponents(key)

        if keyComponents.contains("lm_head") {
            result.skippedHead += 1
            continue
        }

        // Restrict phase-1 splitting to transformer hidden layers.
        if !keyComponents.contains("layers") {
            result.skippedNonHidden += 1
            continue
        }
        if policy.restrictToMLP && !keyComponents.contains("mlp") {
            result.skippedNonMLP += 1
            continue
        }

        guard let linear = module as? Linear else {
            result.skippedType += 1
            continue
        }

        if linear is QuantizedLinear {
            result.skippedQuantized += 1
            continue
        }

        guard linear.weight.ndim == 2 else {
            result.skippedInvalidShape += 1
            continue
        }

        let sharding = selectSharding(for: keyComponents, linear: linear)
        let splitDimensionSize =
            (sharding == .allToSharded) ? linear.weight.dim(0) : linear.weight.dim(1)
        guard splitDimensionSize >= policy.minOutputFeatures else {
            result.skippedSmall += 1
            continue
        }

        guard let split = splitDimension(totalFeatures: splitDimensionSize, policy: policy) else {
            result.skippedSplit += 1
            continue
        }

        guard let wrapped = DualDeviceLinear(
            linear: linear,
            sharding: sharding,
            gpuShardFeatures: split.gpuShard,
            aneShardFeatures: split.aneShard,
            minPrefillTokens: policy.minPrefillTokens,
            synchronizeBranchesBeforeMerge: policy.synchronizeBranchesBeforeMerge
        ) else {
            result.skippedInvalidShape += 1
            continue
        }

        replacements.append((key, wrapped))
        result.wrapped += 1
        switch sharding {
        case .allToSharded:
            result.wrappedAllToSharded += 1
        case .shardedToAll:
            result.wrappedShardedToAll += 1
        }
    }

    if !replacements.isEmpty {
        model.update(modules: ModuleChildren.unflattened(replacements))
    }

    return result
}
