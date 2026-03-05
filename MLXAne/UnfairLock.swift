import Foundation
import os

final class UnfairLock: @unchecked Sendable {
    private var lock = os_unfair_lock()

    @inline(__always)
    func withLock<R>(_ body: () throws -> R) rethrows -> R {
        os_unfair_lock_lock(&lock)
        defer { os_unfair_lock_unlock(&lock) }

        return try body()
    }
}
