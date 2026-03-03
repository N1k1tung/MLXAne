import Foundation
import MLX
import MLXLMCommon
import MLXNN

struct DualDeviceRewriteResult: Sendable, CustomStringConvertible {
    var visited = 0
    var wrapped = 0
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

private func splitRows(outputFeatures: Int, policy: DualDevicePolicy) -> (gpuRows: Int, aneRows: Int)? {
    let align = max(policy.splitAlign, 1)
    guard outputFeatures >= max(policy.minOutputFeatures, align * 2) else {
        return nil
    }

    let targetAneRows = Int(Double(outputFeatures) * policy.aneFraction)
    var aneRows = alignedDown(targetAneRows, align: align)
    if aneRows < align {
        aneRows = align
    }

    let maxAneRows = alignedDown(outputFeatures - align, align: align)
    if aneRows > maxAneRows {
        aneRows = maxAneRows
    }

    let gpuRows = outputFeatures - aneRows
    guard aneRows >= align, gpuRows >= align else {
        return nil
    }

    guard aneRows % align == 0, gpuRows % align == 0 else {
        return nil
    }

    return (gpuRows, aneRows)
}

private func keyPathComponents(_ key: String) -> [String] {
    key.split(separator: ".").map(String.init)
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

        let outputFeatures = linear.weight.dim(0)
        guard outputFeatures >= policy.minOutputFeatures else {
            result.skippedSmall += 1
            continue
        }

        guard let split = splitRows(outputFeatures: outputFeatures, policy: policy) else {
            result.skippedSplit += 1
            continue
        }

        guard let wrapped = DualDeviceLinear(
            linear: linear,
            gpuRows: split.gpuRows,
            aneRows: split.aneRows,
            minPrefillTokens: policy.minPrefillTokens,
            synchronizeBranchesBeforeMerge: policy.synchronizeBranchesBeforeMerge
        ) else {
            result.skippedInvalidShape += 1
            continue
        }

        replacements.append((key, wrapped))
        result.wrapped += 1
    }

    if !replacements.isEmpty {
        model.update(modules: ModuleChildren.unflattened(replacements))
    }

    return result
}
