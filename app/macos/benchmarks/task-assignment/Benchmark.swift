import Foundation
import FoundationModels

private enum Fixtures {
    struct Member: Decodable {
        let handle: String
        let name: String
        let capabilities: [String]
        let canDo: String
        let goodAt: String
        let canAccess: String
        let groupRole: String?
        let benchmarks: String?
    }

    struct Case: Decodable {
        struct Message: Decodable {
            let agent: String?
            let text: String
        }

        let id: String
        let category: String
        let members: [String]
        let message: String
        let expected: [String]
        let unreachable: [String]?
        let busy: [String]?
        let previous: String?
        let history: [Message]?
        let groupDescription: String?
        let hasAttachments: Bool?
    }
}

private struct Trial {
    let fixture: Fixtures.Case
    let context: TaskChatResponder.Context
    let handles: [UUID: String]

    init(_ fixture: Fixtures.Case, members: [Fixtures.Member], pass: Int) {
        self.fixture = fixture
        var handles: [UUID: String] = [:]
        let offset = (pass - 1) % fixture.members.count
        let ordered = fixture.members.dropFirst(offset) + fixture.members.prefix(offset)
        let candidates = ordered.map { handle in
            let member = members.first { $0.handle == handle }!
            // Fresh IDs keep prior calls and fixture order from becoming cues.
            let id = UUID()
            handles[id] = handle
            return TaskChatResponder.Candidate(
                id: id, name: member.name, handle: handle, capabilities: member.capabilities,
                profile: .init(profile: .init(canDo: member.canDo, goodAt: member.goodAt,
                                             canAccess: member.canAccess, benchmarks: member.benchmarks),
                               groupRole: member.groupRole, handle: handle),
                isAvailable: !(fixture.busy ?? []).contains(handle)
            )
        }
        let history = (fixture.history ?? []).map { item in
            let candidate = candidates.first { $0.handle == item.agent }
            let author: TaskChatMessage.Author = candidate.map {
                .bot(id: $0.id, name: $0.name, avatarColor: nil, avatarImage: nil)
            } ?? .user
            return TaskChatMessage(author: author, text: item.text)
        }
        self.handles = handles
        self.context = .init(text: fixture.message, history: history, candidates: candidates,
                             previousResponderID: candidates.first { $0.handle == fixture.previous }?.id,
                             hasAttachments: fixture.hasAttachments ?? false, groupDescription: fixture.groupDescription)
    }
}

private struct Variant {
    let name: String
    let instructions: String
    let promptSuffix: String?

    func prompt(from payload: String) -> String {
        guard let promptSuffix else { return payload }
        return payload + "\n\n" + promptSuffix
    }
}

private struct Result: Encodable {
    let variant: String
    let id: String
    let category: String
    let pass: Int
    let expected: [String]
    let fallback: String
    let model: String?
    let assigned: String
    let status: String
    let milliseconds: Int
    let correct: Bool
    let unreachable: Bool
    let detail: String?
}

private struct BenchmarkError: LocalizedError {
    let message: String
    var errorDescription: String? { message }
}

@main
private enum Benchmark {
    static func main() async {
        do {
            try await runBenchmark()
        } catch {
            FileHandle.standardError.write(Data("Task assignment benchmark: \(error.localizedDescription)\n".utf8))
            exit(1)
        }
    }

    private static func runBenchmark() async throws {
        let args = Array(CommandLine.arguments.dropFirst())
        guard args.count >= 3, ["dev", "holdout"].contains(args[1]),
              let passes = Int(args[2]), passes > 0 else {
            throw BenchmarkError(message: "Usage: run.sh dev|holdout PASSES [PROMPT_FILE ...]")
        }
        guard SystemLanguageModel.default.isAvailable else {
            throw BenchmarkError(message: "Apple Intelligence is unavailable: \(SystemLanguageModel.default.availability)")
        }

        let folder = URL(fileURLWithPath: args[0])
        let data = try Data(contentsOf: folder.appendingPathComponent("\(args[1]).json"))
        let decoder = JSONDecoder()
        let cases = try decoder.decode([Fixtures.Case].self, from: data)
        let memberData = try Data(contentsOf: folder.appendingPathComponent("members.json"))
        let members = try decoder.decode([Fixtures.Member].self, from: memberData)
        try validate(cases: cases, members: members)

        var variants = [Variant(name: "production", instructions: TaskChatResponder.instructions, promptSuffix: nil)]
        for path in args.dropFirst(3) {
            let file = URL(fileURLWithPath: path)
            let name = file.deletingPathExtension().lastPathComponent
            let parts = try String(contentsOf: file, encoding: .utf8).components(separatedBy: "\n--- payload suffix ---\n")
                .map { $0.trimmingCharacters(in: .whitespacesAndNewlines) }
            guard !variants.contains(where: { $0.name == name }), parts.count <= 2,
                  parts.allSatisfy({ !$0.isEmpty }) else {
                throw BenchmarkError(message: "Invalid or duplicate prompt variant: \(name)")
            }
            variants.append(Variant(name: name, instructions: parts[0], promptSuffix: parts.dropFirst().first))
        }

        let encoder = JSONEncoder()
        encoder.outputFormatting = [.sortedKeys, .withoutEscapingSlashes]
        for pass in 1...passes {
            for (index, fixture) in cases.enumerated() {
                let trial = Trial(fixture, members: members, pass: pass)
                let prompt = TaskChatResponder.prompt(for: trial.context)
                let fallback = TaskChatResponder.fallback(for: trial.context).flatMap { trial.handles[$0] }!
                // Alternate which variant goes first to spread warm-up effects.
                let start = (index + pass - 1) % variants.count
                for variant in variants.dropFirst(start) + variants.prefix(start) {
                    let result = await run(variant: variant, payload: prompt, trial: trial,
                                           fallback: fallback, pass: pass)
                    FileHandle.standardOutput.write(try encoder.encode(result) + Data([10]))
                }
            }
        }
    }

    private static func validate(cases: [Fixtures.Case], members: [Fixtures.Member]) throws {
        let handles = Set(members.map(\.handle))
        guard handles.count == members.count, Set(cases.map(\.id)).count == cases.count else {
            throw BenchmarkError(message: "Duplicate fixture member or case")
        }
        for item in cases {
            let eligible = Set(item.members)
            let expected = Set(item.expected)
            let unreachable = Set(item.unreachable ?? [])
            let references = Set((item.busy ?? []) + (item.history ?? []).compactMap(\.agent) + [item.previous].compactMap { $0 })
            let routingMembers = members.filter { eligible.contains($0.handle) }.map {
                TaskChatMember(id: UUID(), name: $0.name, handle: $0.handle)
            }
            guard (2...24).contains(eligible.count), eligible.count == item.members.count,
                  eligible.isSubset(of: handles), references.isSubset(of: eligible),
                  !expected.isEmpty, expected.isSubset(of: eligible), unreachable.isSubset(of: eligible),
                  expected.isDisjoint(with: unreachable), !TaskChatRouting.isContinuationRequest(item.message),
                  TaskChatRouting.addressedRecipients(in: item.message, members: routingMembers)?.isEmpty == true else {
                throw BenchmarkError(message: "Invalid fixture: \(item.id)")
            }
        }
    }

    private static func run(variant: Variant, payload: String, trial: Trial,
                            fallback: String, pass: Int) async -> Result {
        let prompt = variant.prompt(from: payload)
        let start = ContinuousClock.now
        let (raw, error): (String?, String?)
        do {
            let session = LanguageModelSession(model: .default, tools: []) { variant.instructions }
            raw = try await session.respond(to: prompt).content
            error = nil
        } catch let failure {
            raw = nil
            error = String(describing: failure)
        }
        let elapsed = ContinuousClock.now - start
        let parts = elapsed.components
        let milliseconds = Int(parts.seconds * 1000 + parts.attoseconds / 1_000_000_000_000_000)
        let context = trial.context
        let model = raw.flatMap {
            TaskChatResponder.selection(from: $0, candidates: context.candidates)
        }.flatMap { trial.handles[$0] }
        let status: String
        if elapsed >= .seconds(4) {
            status = "timeout"
        } else if error != nil {
            status = "error"
        } else {
            status = model == nil ? "invalid" : "selected"
        }
        let assigned = status == "selected" ? (model ?? fallback) : fallback
        let fixture = trial.fixture
        return Result(variant: variant.name, id: fixture.id, category: fixture.category, pass: pass,
                      expected: fixture.expected, fallback: fallback, model: model,
                      assigned: assigned, status: status, milliseconds: milliseconds,
                      correct: fixture.expected.contains(assigned),
                      unreachable: (fixture.unreachable ?? []).contains(assigned),
                      detail: error ?? (model == nil ? raw : nil))
    }
}
