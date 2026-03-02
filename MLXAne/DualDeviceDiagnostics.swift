import Foundation
import MLX

enum DualDeviceMode: String, Sendable {
    case dualGPUANE = "dual-gpu-ane"
    case aneOnly = "ane-only"
}

struct DualDeviceDiagnostics: Sendable, CustomStringConvertible {
    let mode: DualDeviceMode
    let policy: DualDevicePolicy
    let gatingReason: String?
    var rewriteResult: DualDeviceRewriteResult?

    static func detect(policy: DualDevicePolicy) -> DualDeviceDiagnostics {
        guard policy.enabled else {
            return DualDeviceDiagnostics(
                mode: .aneOnly,
                policy: policy,
                gatingReason: "disabled-by-policy",
                rewriteResult: nil
            )
        }

        guard Device.isAvailable(.gpu) else {
            return DualDeviceDiagnostics(
                mode: .aneOnly,
                policy: policy,
                gatingReason: "gpu-unavailable",
                rewriteResult: nil
            )
        }

        guard Device.isAvailable(.ane) else {
            return DualDeviceDiagnostics(
                mode: .aneOnly,
                policy: policy,
                gatingReason: "ane-unavailable",
                rewriteResult: nil
            )
        }

        guard ANE.runtimeIsAvailable else {
            let reason = ANE.runtimeUnavailableReason
            return DualDeviceDiagnostics(
                mode: .aneOnly,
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
        if isDualModeEnabled {
            return .gpu
        }
        return Device.isAvailable(.ane) ? .ane : .gpu
    }

    var description: String {
        var parts = [
            "mode=\(mode.rawValue)",
            "aneFraction=\(policy.aneFraction)",
            "splitAlign=\(policy.splitAlign)",
            "minOutputFeatures=\(policy.minOutputFeatures)",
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
