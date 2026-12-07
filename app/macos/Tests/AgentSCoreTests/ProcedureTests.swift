import Foundation
import Testing
@testable import AgentSCore

@Suite("Procedures")
struct ProcedureTests {
    private let route = AgentMemoryRoute(privacy: .fullyPrivate, harness: .deepSeek, provider: .ollama,
                                         ollamaInference: .local, model: "synthetic")
    private let otherRoute = AgentMemoryRoute(privacy: .localVM, harness: .deepSeek, provider: .openRouter,
                                              model: "synthetic")
    private let fingerprint = "1.0/deepseek/-"

    // MARK: - Building blocks

    private func contract(preconditionCommand: String? = "test -f /tmp/input",
                          postconditionCommand: String? = "test -f /tmp/output",
                          signature: String = "input missing") throws -> ProcedureContract {
        try ProcedureContract(
            preconditions: [try ProcedureCheck(summary: "the input exists", command: preconditionCommand)],
            postconditions: [try ProcedureCheck(summary: "the output exists", command: postconditionCommand)],
            failureSignatures: [signature])
    }

    private func procedure(intent: String = "Convert the newest invoice to PDF",
                           code: String = "echo convert", contract: ProcedureContract? = nil,
                           fingerprint: String? = nil,
                           status: ProcedureStatus = .candidate) throws -> Procedure {
        try Procedure(intent: intent, code: code, contract: try contract ?? self.contract(),
                      fingerprint: fingerprint ?? self.fingerprint,
                      provenance: try ProcedureProvenance(origin: .manual), status: status)
    }

    private func episode(_ task: String = "Convert the invoice to PDF", tools: [String] = ["bash", "read_file"],
                         outcome: Episode.Outcome, fingerprint: String = "1.0/deepseek/-") -> Episode {
        Episode(task: task, outcome: outcome,
                steps: tools.map { Episode.Step(tool: $0, summary: "step") },
                routeKey: "route", fingerprint: fingerprint)
    }

    // MARK: - The contract is what makes it a procedure

    @Test func contractNeedsBothProbes() throws {
        #expect(throws: ProcedureError.self) {
            _ = try ProcedureContract(preconditions: [try ProcedureCheck(summary: "looks right")],
                                  postconditions: [try ProcedureCheck(summary: "the file exists",
                                                                      command: "test -f out")],
                                  failureSignatures: ["nothing happened"])
        }
        #expect(throws: ProcedureError.self) {
            _ = try ProcedureContract(preconditions: [try ProcedureCheck(summary: "the input exists",
                                                                     command: "test -f in")],
                                  postconditions: [try ProcedureCheck(summary: "it looks done")],
                                  failureSignatures: ["nothing happened"])
        }
    }

    @Test func contractNeedsANamedFailure() throws {
        #expect(throws: ProcedureError.self) {
            _ = try ProcedureContract(preconditions: [try ProcedureCheck(summary: "a", command: "true")],
                                  postconditions: [try ProcedureCheck(summary: "b", command: "true")],
                                  failureSignatures: ["  "])
        }
    }

    @Test func activeProcedureRequiresEvidence() throws {
        let verification = try ProcedureVerification(runs: 3, fingerprint: fingerprint,
                                                     routeKey: route.continuationKey)
        #expect(throws: ProcedureError.self) {
            _ = try self.procedure(status: .active)
        }
        let active = try Procedure(intent: "Convert the newest invoice to PDF", code: "echo convert",
                                   contract: try contract(), fingerprint: fingerprint,
                                   provenance: try ProcedureProvenance(origin: .manual),
                                   status: .active, verification: verification)
        #expect(active.status == .active)
    }

    @Test func verificationCannotBeClaimedWithoutRunsOrAPerson() throws {
        #expect(throws: ProcedureError.self) {
            _ = try ProcedureVerification(runs: 1, fingerprint: "1.0/deepseek/-",
                                          routeKey: route.continuationKey)
        }
        #expect(throws: ProcedureError.self) {
            _ = try ProcedureVerification(runs: 0, fingerprint: "", routeKey: route.continuationKey)
        }
        #expect(throws: ProcedureError.self) {
            _ = try ProcedureVerification(runs: 3, fingerprint: "1.0/deepseek/-", routeKey: " ")
        }
        #expect(try ProcedureVerification(isUserConfirmed: true, fingerprint: "1.0/deepseek/-",
                                          routeKey: route.continuationKey).isSufficient)
    }

    // MARK: - Library gates

    @Test func libraryRejectsNearDuplicates() throws {
        var library = ProcedureLibrary()
        try library.add(try procedure())
        #expect(throws: ProcedureError.self) {
            _ = try library.add(try self.procedure())
        }
        try library.add(try procedure(code: "echo other",
                                      contract: try contract(signature: "the converter crashed")))
        #expect(library.procedures.count == 2)
    }

    @Test func promotionNeedsEvidence() throws {
        var library = ProcedureLibrary()
        let candidate = try procedure()
        try library.add(candidate)
        let evidence = try ProcedureVerification(runs: 3, fingerprint: fingerprint,
                                                 routeKey: route.continuationKey)
        #expect(try library.verify(id: candidate.id, with: evidence))
        #expect(library.procedure(id: candidate.id)?.status == .active)
        #expect(try !library.verify(id: candidate.id, with: evidence))
        #expect(throws: ProcedureError.self) {
            _ = try library.verify(id: UUID(), with: evidence)
        }
    }

    @Test func reVerificationMovesTheFingerprintAndRetirementIsFinal() throws {
        var library = ProcedureLibrary()
        let candidate = try procedure()
        try library.add(candidate)
        try library.verify(id: candidate.id, with: try ProcedureVerification(runs: 3, fingerprint: fingerprint,
                                                                             routeKey: route.continuationKey))
        try library.verify(id: candidate.id, with: try ProcedureVerification(runs: 3, fingerprint: "2.0/deepseek/-",
                                                                             routeKey: route.continuationKey))
        #expect(library.procedure(id: candidate.id)?.fingerprint == "2.0/deepseek/-")
        try library.retire(id: candidate.id)
        #expect(library.procedure(id: candidate.id)?.status == .retired)
        #expect(throws: ProcedureError.self) {
            _ = try library.verify(id: candidate.id, with: try ProcedureVerification(
                isUserConfirmed: true, fingerprint: "2.0/deepseek/-", routeKey: route.continuationKey))
        }
    }

    // MARK: - Per-route lockfile

    @Test func activationIsPerRouteAndExpiresWithTheEnvironment() throws {
        var library = ProcedureLibrary()
        let candidate = try procedure()
        try library.add(candidate)
        try library.verify(id: candidate.id, with: try ProcedureVerification(
            runs: 3, fingerprint: fingerprint, routeKey: route.continuationKey))
        let verified = try #require(library.procedure(id: candidate.id))

        var manifest = ProcedureActivationManifest()
        try manifest.activate(verified, continuationKey: route.continuationKey, fingerprint: fingerprint)
        #expect(manifest.isActive(procedureID: verified.id, continuationKey: route.continuationKey,
                                  fingerprint: fingerprint))
        #expect(!manifest.isActive(procedureID: verified.id, continuationKey: route.continuationKey,
                                   fingerprint: "2.0/x/-"))
        #expect(!manifest.isActive(procedureID: verified.id, continuationKey: otherRoute.continuationKey,
                                   fingerprint: fingerprint))
        let pruned = manifest.prune(continuationKey: route.continuationKey, keeping: "2.0/x/-")
        #expect(pruned)
        #expect(!manifest.isActive(procedureID: verified.id, continuationKey: route.continuationKey,
                                   fingerprint: fingerprint))
        #expect(throws: ProcedureError.unavailableRoute) {
            _ = try manifest.activate(verified, continuationKey: "", fingerprint: fingerprint)
        }
    }

    /// The gap this guards: evidence gathered on one route must not be usable on another, and evidence
    /// gathered in one environment must not be usable in another.
    @Test func activationRequiresEvidenceForThisRouteAndEnvironment() throws {
        var library = ProcedureLibrary()
        let candidate = try procedure()
        try library.add(candidate)
        try library.verify(id: candidate.id, with: try ProcedureVerification(
            runs: 3, fingerprint: fingerprint, routeKey: route.continuationKey))
        let verified = try #require(library.procedure(id: candidate.id))

        var manifest = ProcedureActivationManifest()
        #expect(throws: ProcedureError.routeMismatch) {
            _ = try manifest.activate(verified, continuationKey: otherRoute.continuationKey,
                                      fingerprint: fingerprint)
        }
        #expect(throws: ProcedureError.fingerprintMismatch) {
            _ = try manifest.activate(verified, continuationKey: route.continuationKey,
                                      fingerprint: "2.0/deepseek/-")
        }
        #expect(manifest.activations.isEmpty)
        #expect(try manifest.activate(verified, continuationKey: route.continuationKey, fingerprint: fingerprint))
    }

    @Test func activationRejectsACandidateWithoutEvidence() throws {
        var manifest = ProcedureActivationManifest()
        let candidate = try procedure()
        #expect(throws: ProcedureError.unverifiedActivation) {
            _ = try manifest.activate(candidate, continuationKey: route.continuationKey, fingerprint: fingerprint)
        }
    }

    @Test func deactivationRemovesOnlyOneRoute() throws {
        var library = ProcedureLibrary()
        let first = try procedure()
        let second = try procedure(intent: "Convert the second invoice to PDF")
        try library.add(first)
        try library.add(second)
        try library.verify(id: first.id, with: try ProcedureVerification(
            runs: 3, fingerprint: fingerprint, routeKey: route.continuationKey))
        try library.verify(id: second.id, with: try ProcedureVerification(
            runs: 3, fingerprint: fingerprint, routeKey: otherRoute.continuationKey))
        let verifiedFirst = try #require(library.procedure(id: first.id))
        let verifiedSecond = try #require(library.procedure(id: second.id))

        var manifest = ProcedureActivationManifest()
        try manifest.activate(verifiedFirst, continuationKey: route.continuationKey, fingerprint: fingerprint)
        // The second route needs its own evidence; activation there is not a copy of the first.
        try manifest.activate(verifiedSecond, continuationKey: otherRoute.continuationKey, fingerprint: fingerprint)
        let deactivated = manifest.deactivate(procedureID: verifiedFirst.id, continuationKey: route.continuationKey)
        #expect(deactivated)
        #expect(!manifest.isActive(procedureID: verifiedFirst.id, continuationKey: route.continuationKey,
                                   fingerprint: fingerprint))
        #expect(manifest.isActive(procedureID: verifiedSecond.id, continuationKey: otherRoute.continuationKey,
                                  fingerprint: fingerprint))
    }

    // MARK: - Recall

    private func activatedLibrary(_ count: Int = 1) throws -> (ProcedureLibrary, ProcedureActivationManifest, [Procedure]) {
        var library = ProcedureLibrary()
        var manifest = ProcedureActivationManifest()
        var procedures: [Procedure] = []
        for index in 0..<count {
            let item = try procedure(intent: "Convert invoice \(index) to PDF", code: "echo \(index)",
                                     contract: try contract(signature: "input \(index) missing"))
            try library.add(item)
            try library.verify(id: item.id, with: try ProcedureVerification(
                runs: 3, fingerprint: fingerprint, routeKey: route.continuationKey))
            let verified = try #require(library.procedure(id: item.id))
            try manifest.activate(verified, continuationKey: route.continuationKey, fingerprint: fingerprint)
            procedures.append(verified)
        }
        return (library, manifest, procedures)
    }

    @Test func recallServesOnlyActivatedProcedures() throws {
        let (library, manifest, _) = try activatedLibrary()
        let context = ProcedureRecall.context(library, manifest: manifest, route: route,
                                              message: "convert the invoice", fingerprint: fingerprint)
        let text = try #require(context)
        #expect(text.contains("Convert invoice 0 to PDF"))
        #expect(text.contains("test -f /tmp/input"))
        #expect(text.contains("input 0 missing"))
        #expect(ProcedureRecall.context(library, manifest: manifest, route: otherRoute,
                                        message: "convert the invoice", fingerprint: fingerprint) == nil)
        #expect(ProcedureRecall.context(library, manifest: manifest, route: route,
                                        message: "convert the invoice", fingerprint: "2.0/x/-") == nil)
    }

    /// A lockfile entry can outlive the evidence it was written for: the procedure is re-verified on
    /// another route or in a newer app version, while this agent's entry still names this one. Recall
    /// re-checks the evidence, so the stale entry is not served.
    @Test func recallStopsWhenTheEvidenceMovesToAnotherRoute() throws {
        var library = ProcedureLibrary()
        let candidate = try procedure()
        try library.add(candidate)
        try library.verify(id: candidate.id, with: try ProcedureVerification(
            runs: 3, fingerprint: fingerprint, routeKey: route.continuationKey))
        var manifest = ProcedureActivationManifest()
        try manifest.activate(try #require(library.procedure(id: candidate.id)),
                              continuationKey: route.continuationKey, fingerprint: fingerprint)
        #expect(ProcedureRecall.context(library, manifest: manifest, route: route,
                                        message: "invoice", fingerprint: fingerprint) != nil)

        try library.verify(id: candidate.id, with: try ProcedureVerification(
            runs: 3, fingerprint: fingerprint, routeKey: otherRoute.continuationKey))
        #expect(ProcedureRecall.context(library, manifest: manifest, route: route,
                                        message: "invoice", fingerprint: fingerprint) == nil)
    }

    @Test func recallStopsWhenTheEvidenceMovesToANewerEnvironment() throws {
        var library = ProcedureLibrary()
        let candidate = try procedure()
        try library.add(candidate)
        try library.verify(id: candidate.id, with: try ProcedureVerification(
            runs: 3, fingerprint: fingerprint, routeKey: route.continuationKey))
        var manifest = ProcedureActivationManifest()
        try manifest.activate(try #require(library.procedure(id: candidate.id)),
                              continuationKey: route.continuationKey, fingerprint: fingerprint)
        #expect(ProcedureRecall.context(library, manifest: manifest, route: route,
                                        message: "invoice", fingerprint: fingerprint) != nil)

        try library.verify(id: candidate.id, with: try ProcedureVerification(
            runs: 3, fingerprint: "2.0/deepseek/-", routeKey: route.continuationKey))
        #expect(ProcedureRecall.context(library, manifest: manifest, route: route,
                                        message: "invoice", fingerprint: fingerprint) == nil)
    }

    @Test func recallIsBoundedAndNeverServesHints() throws {
        let (library, manifest, _) = try activatedLibrary(5)
        let text = try #require(ProcedureRecall.context(library, manifest: manifest, route: route,
                                                        message: "invoice", fingerprint: fingerprint))
        #expect(text.occurrences(of: "\"intent\"") <= ProcedureRecall.maxEntries)
        #expect(text.utf8.count <= ProcedureRecall.maxContextBytes)

        var hinted = library
        try hinted.addHint(try ProcedureHint(signature: "invoice|bash", intent: "Convert a hinted invoice",
                                             steps: [.init(tool: "bash", summary: "run"),
                                                     .init(tool: "read_file", summary: "check")],
                                             verifiedSuccesses: 9, attempts: 9, episodeIDs: [],
                                             fingerprint: fingerprint))
        #expect(ProcedureRecall.context(hinted, manifest: manifest, route: route,
                                        message: "hinted invoice", fingerprint: fingerprint)?.contains("hinted") != true)
    }

    // MARK: - Learning

    @Test func minerNeedsThreeVerifiedTurnsOfTheSameShape() {
        let two = [episode(outcome: .verifiedSuccess), episode(outcome: .verifiedSuccess)]
        #expect(ProcedureMiner.mine(two, existing: ProcedureLibrary()).isEmpty)

        let three = two + [episode(outcome: .verifiedSuccess)]
        let hints = ProcedureMiner.mine(three, existing: ProcedureLibrary())
        #expect(hints.count == 1)
        #expect(hints.first?.verifiedSuccesses == 3)
        #expect(hints.first?.steps.count == 2)
    }

    @Test func minerIgnoresUnverifiedAndDivergingTurns() {
        let unverified = (0..<3).map { _ in episode(outcome: .unverified) }
        #expect(ProcedureMiner.mine(unverified, existing: ProcedureLibrary()).isEmpty)

        let diverging = [
            episode(outcome: .verifiedSuccess),
            episode(outcome: .verifiedSuccess),
            episode(tools: ["browser_click", "browser_fill"], outcome: .verifiedSuccess),
        ]
        let hints = ProcedureMiner.mine(diverging, existing: ProcedureLibrary())
        #expect(hints.isEmpty)
    }

    @Test func minerDoesNotRepeatAKnownHint() throws {
        let three = (0..<3).map { _ in episode(outcome: .verifiedSuccess) }
        var library = ProcedureLibrary()
        let first = try #require(ProcedureMiner.mine(three, existing: library).first)
        try library.addHint(first)
        #expect(ProcedureMiner.mine(three, existing: library).isEmpty)
    }

    @Test func minerKeepsSecretsOutOfEvidence() {
        let secret = "OPENAI_API_KEY=sk-abcdef1234567890abcdef and passwd: hunter2"
        let task = "Set the key: \(secret)"
        let defanged = EpisodeRedaction.redact(task)
        #expect(!defanged.contains("sk-abcdef1234567890"))
        #expect(!defanged.contains("hunter2"))
        let stored = Episode(task: task, outcome: .verifiedSuccess,
                             steps: [Episode.Step(tool: "bash", summary: secret)],
                             routeKey: "r", fingerprint: "f").redacted()
        #expect(!stored.task.contains("hunter2"))
        #expect(!stored.steps[0].summary.contains("hunter2"))
    }

    @Test func libraryRoundTripsThroughJSON() throws {
        var library = ProcedureLibrary()
        let item = try procedure()
        try library.add(item)
        try library.verify(id: item.id, with: try ProcedureVerification(
            runs: 3, fingerprint: fingerprint, routeKey: route.continuationKey))
        try library.addHint(try ProcedureHint(signature: "s|t", intent: "Do a thing",
                                              steps: [.init(tool: "bash", summary: "a"), .init(tool: "read_file", summary: "b")],
                                              verifiedSuccesses: 3, attempts: 3, episodeIDs: [],
                                              fingerprint: fingerprint))
        let decoder = JSONDecoder()
        let data = try JSONEncoder().encode(library)
        let decoded = try decoder.decode(ProcedureLibrary.self, from: data)
        #expect(decoded.revision == library.revision)
        #expect(decoded.procedures.first?.contract == item.contract)
        // The route binding survives storage; it is what activation and recall re-check.
        #expect(decoded.procedure(id: item.id)?.verification?.routeKey == route.continuationKey)
        #expect(decoded.procedure(id: item.id)?.isVerified(on: route.continuationKey,
                                                          fingerprint: fingerprint) == true)
        #expect(decoded.hints.count == 1)
    }
}

private extension String {
    func occurrences(of needle: String) -> Int {
        components(separatedBy: needle).count - 1
    }
}
