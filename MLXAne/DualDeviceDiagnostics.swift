import Foundation
import MLX

enum DualDeviceMode: String, Sendable {
    case dualGPUANE = "dual-gpu-ane"
    case aneOnly = "ane-only"
    case gpuOnly = "gpu-only"
}

struct DualDeviceDiagnostics: Sendable, CustomStringConvertible {
    let mode: DualDeviceMode
    let policy: DualDevicePolicy
    let gatingReason: String?
    var rewriteResult: DualDeviceRewriteResult?

    static func detect(policy: DualDevicePolicy) -> DualDeviceDiagnostics {
        guard Device.isAvailable(.gpu) else {
            return DualDeviceDiagnostics(
                mode: .gpuOnly,
                policy: policy,
                gatingReason: "gpu-unavailable",
                rewriteResult: nil
            )
        }

        guard Device.isAvailable(.ane) else {
            return DualDeviceDiagnostics(
                mode: .gpuOnly,
                policy: policy,
                gatingReason: "ane-unavailable",
                rewriteResult: nil
            )
        }

        guard ANE.runtimeIsAvailable else {
            let reason = ANE.runtimeUnavailableReason
            return DualDeviceDiagnostics(
                mode: .gpuOnly,
                policy: policy,
                gatingReason: reason.isEmpty ? "ane-runtime-unavailable" : reason,
                rewriteResult: nil
            )
        }

        return DualDeviceDiagnostics(
            mode: .dualGPUANE,
            policy: policy,
            gatingReason: nil,
            rewriteResult: nil
        )
    }

    var isDualModeEnabled: Bool {
        mode == .dualGPUANE
    }

    var defaultDevice: Device {
        switch mode {
        case .dualGPUANE, .gpuOnly:
            return .gpu
        case .aneOnly:
            return .ane
        }
    }

    var description: String {
        var parts = [
            "mode=\(mode.rawValue)",
            "aneFraction=\(policy.aneFraction)",
            "splitAlign=\(policy.splitAlign)",
            "minOutputFeatures=\(policy.minOutputFeatures)",
            "minPrefillTokens=\(policy.minPrefillTokens)",
            "restrictToMLP=\(policy.restrictToMLP)",
            "syncBranches=\(policy.synchronizeBranchesBeforeMerge)",
        ]

        if let gatingReason {
            parts.append("gatingReason=\(gatingReason)")
        }

        if let rewriteResult {
            parts.append("rewrite={\(rewriteResult)}")
        }

        return parts.joined(separator: " ")
    }
}
