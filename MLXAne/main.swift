//
//  main.swift
//  MLXAne
//
//  Created by Nikita Rodin on 4.02.25.
//

import CoreImage
import Foundation
import MLX
import MLXLLM
import MLXLMCommon
import AVFAudio

actor ChatEngine {
    private var session: ChatSession?
    let maxTokens = 4096

    func loadSessionIfNeeded() async throws {
        if session != nil { return }
        let time = try await measure {
            let modelFactory: ModelFactory = LLMModelFactory.shared
            let model: ModelConfiguration = LLMRegistry.qwen3_0_6b_4bit
            print("Loading model \(model.name)")
            let modelContainer = try await modelFactory.loadContainer(configuration: model)
            self.session = ChatSession(modelContainer)
        }
        print("Model loaded in \(time) seconds.")
    }

    func respond(to prompt: String) async throws {
        try await loadSessionIfNeeded()
        guard let session else { throw NSError(domain: "ChatEngine", code: 1, userInfo: [NSLocalizedDescriptionKey: "Failed to initialize session."]) }
        let time = try await measure {
            let response = try await session.respond(to: prompt)
            print(response, terminator: "")
            fflush(stdout)
        }
        print("Responded in \(time) seconds.")
    }
}

@MainActor
final class Main {

    private var isThinking = false {
        didSet {
            if isThinking {
                inputSource.pause()
            }
            else {
                inputSource.run()
            }
        }
    }
    private let runLoop = RunLoop.current
    private let inputSource = InputSource()
    private let engine = ChatEngine()

    func main() {
        print("Welcome to the Swift CLI app! Type 'bye' to exit.")

        inputSource.onInput = { [weak self] input in
            guard let self else { return }

            guard !isThinking else { return }

            let prompt = input
            Task { [weak self] in
                await MainActor.run {
                    self?.isThinking = true
                }
                do {
                    try await self?.run(prompt: prompt)
                }
                catch {
                    print(error)
                }
                await MainActor.run {
                    self?.isThinking = false
                }
            }
        }
        runLoop.run()
    }

//    func resolvePrompt(configuration: ModelConfiguration) throws -> String {
//        let prompt = self.prompt ?? configuration.defaultPrompt
//        if prompt.hasPrefix("@") {
//            let names = prompt.split(separator: ",").map { String($0.dropFirst()) }
//            return try names.map { try String(contentsOfFile: $0) }.joined(separator: "\n")
//        } else {
//            return prompt
//        }
//    }

    func loadSession() async throws {
        try await engine.loadSessionIfNeeded()
    }

    func run(prompt: String) async throws {
        try await engine.respond(to: prompt)
    }

}

@MainActor
class InputSource {
    var onInput: ((String) -> Void)?
    private var isRunning = false
    private let queue = DispatchQueue.global(qos: .background)
    init() {
        run()
    }

    func pause() {
        self.isRunning = false
    }

    func run() {
        isRunning = true
        queue.async { [weak self] in
            guard let self else { return }
            // Background loop to read from stdin
            while true {
                if isRunning {
                    print("\nEnter a command:", terminator: " ")
                }
                guard let input = readLine() else {
                    Thread.sleep(forTimeInterval: 0.1)
                    continue
                }
                Task { @MainActor [weak self] in
                    guard let self else { return }
                    if self.isRunning {
                        self.onInput?(input)
                    }
                }
                Thread.sleep(forTimeInterval: 0.1)
            }
        }
    }
}

Main().main()

/// Argument package for adjusting and reporting memory use.
struct MemoryTracker: Sendable {

    var memoryStats = false

    var cacheSize: Int?

    var memorySize: Int?

    var startMemory: GPU.Snapshot?

    mutating func start<L>(_ load: @Sendable () async throws -> L) async throws -> L {
        if let cacheSize {
            Memory.cacheLimit = cacheSize * 1024 * 1024
        }

        if let memorySize {
            Memory.memoryLimit = memorySize * 1024 * 1024
        }

        let result = try await load()
        startMemory = Memory.snapshot()

        return result
    }

    mutating func start() {
        if let cacheSize {
            Memory.cacheLimit = cacheSize * 1024 * 1024
        }

        if let memorySize {
            Memory.memoryLimit = memorySize * 1024 * 1024
        }

        startMemory = Memory.snapshot()
    }

    func reportCurrent() {
        if memoryStats {
            let memory = Memory.snapshot()
            print(memory.description)
        }
    }

    func reportMemoryStatistics() {
        if memoryStats, let startMemory {
            let endMemory = Memory.snapshot()

            print("=======")
            print("Memory size: \(Memory.memoryLimit / 1024)K")
            print("Cache size:  \(Memory.cacheLimit / 1024)K")

            print("")
            print("=======")
            print("Starting memory")
            print(startMemory.description)

            print("")
            print("=======")
            print("Ending memory")
            print(endMemory.description)

            print("")
            print("=======")
            print("Growth")
            print(startMemory.delta(endMemory).description)

        }
    }
}

enum Models {
    fileprivate static let local_devstral24B6bit = ModelConfiguration(
        directory: userDir
            .appendingPathComponent("mlx_model"),
        defaultPrompt: "You are a coding assistant, user will ask you to remember a codebase or write new code in it according to his needs using remembered code when possible"
    )

    fileprivate static let mistral24B6bit = ModelConfiguration(
        id: "mlx-community/Mistral-Small-24B-Instruct-2501-6bit",
        defaultPrompt: "You are a coding assistant, user will ask you to remember a codebase or write new code in it according to his needs using remembered code when possible"
    )

    fileprivate static let local_mistral24B6bit = ModelConfiguration(
        directory: userDir
            .appendingPathComponent(".cache/huggingface/hub/models--mlx-community--Mistral-Small-24B-Instruct-2501-6bit")
            .appendingPathComponent("snapshots/cea4074aab7a87d6638060c9301490e59477fc60"),
        defaultPrompt: "You are a coding assistant, user will ask you to remember a codebase or write new code in it according to his needs using remembered code when possible"
    )

    fileprivate static let qwenCoder1_5B4bit = ModelConfiguration(
        id: "mlx-community/Qwen2.5-Coder-1.5B-4bit",
        defaultPrompt: "You are a coding assistant, user will ask you to remember a codebase or write new code in it according to his needs using remembered code when possible"
    )

    fileprivate static let qwenCoder0_5B8bit = ModelConfiguration(
        id: "mlx-community/Qwen2.5-Coder-0.5B-Instruct-8bit",
        defaultPrompt: "You are a coding assistant, user will ask you to remember a codebase or write new code in it according to his needs using remembered code when possible"
    )

    private static let userDir = FileManager.default.urls(for: .documentDirectory, in: .userDomainMask).first!
        .deletingLastPathComponent()
}
