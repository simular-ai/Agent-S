import SwiftUI
import AgentSCore

/// Learned procedures for the selected agent: what may be recalled on this route, what is still a
/// candidate, and the raw turns the miner reads. "Learn now" is the manual trigger.
struct ProceduresView: View {
    @EnvironmentObject private var model: AppModel
    @EnvironmentObject private var agent: AgentSession
    @State private var isExpanded = false
    @State private var draft: ProcedureDraft?
    @State private var actionError: String?

    var body: some View {
        DisclosureGroup(isExpanded: $isExpanded) {
            content.padding(.top, 8)
        } label: {
            VStack(alignment: .leading, spacing: 4) {
                Text("Procedures").font(.headline).accessibilityAddTraits(.isHeader)
                Text(counts).font(.caption).foregroundStyle(.secondary)
                if let error = model.procedureError {
                    Text(error).font(.caption).foregroundStyle(.red)
                }
            }
        }
        .sheet(item: $draft) { ProcedureEditor(draft: $0) }
        .alert("Couldn’t update procedures", isPresented: Binding(
            get: { actionError != nil }, set: { if !$0 { actionError = nil } }
        )) {
            Button("OK", role: .cancel) { actionError = nil }
        } message: {
            Text(actionError ?? "")
        }
        .onAppear {
            if model.procedureLibrary.procedures.isEmpty { model.refreshProcedures() }
        }
    }

    private var route: AgentMemoryRoute { model.memoryRoute(for: agent) }
    private var fingerprint: String { agent.procedureEnvironment().fingerprint }

    private var activeHere: [Procedure] {
        model.procedureLibrary.procedures.filter {
            $0.status == .active && $0.isVerified(on: route.continuationKey, fingerprint: fingerprint)
                && agent.procedureActivations.isActive(procedureID: $0.id,
                                                       continuationKey: route.continuationKey,
                                                       fingerprint: fingerprint)
        }
    }

    private var candidates: [Procedure] {
        model.procedureLibrary.procedures.filter { $0.status == .candidate }
    }

    private var otherActive: [Procedure] {
        let here = Set(activeHere.map(\.id))
        return model.procedureLibrary.procedures.filter { $0.status == .active && !here.contains($0.id) }
    }

    private var counts: String {
        let hints = model.procedureLibrary.hints.count
        return "\(activeHere.count) active on this route · \(candidates.count) candidate · \(hints) hint"
    }

    private var content: some View {
        VStack(alignment: .leading, spacing: 12) {
            HStack(spacing: 8) {
                Button { model.learnProcedures() } label: {
                    Label(model.procedureLearning ? "Learning…" : "Learn now", systemImage: "moon.zzz")
                }
                .buttonStyle(.bordered)
                .controlSize(.small)
                .disabled(model.procedureLearning)
                Spacer(minLength: 0)
                Button { draft = ProcedureDraft() } label: { Label("New procedure", systemImage: "plus") }
                    .buttonStyle(.bordered)
                    .controlSize(.small)
            }
            if let summary = model.procedureSummary {
                Text(summary).font(.caption).foregroundStyle(.secondary)
                    .fixedSize(horizontal: false, vertical: true)
            }
            if activeHere.isEmpty, candidates.isEmpty, model.procedureLibrary.hints.isEmpty {
                VStack(alignment: .leading, spacing: 3) {
                    Text("Nothing learned yet").font(.callout.weight(.medium))
                    Text("Finish a few turns, mark the ones that really worked below, then learn from them. "
                         + "A procedure is only served after you have checked it on this route.")
                        .font(.caption).foregroundStyle(.secondary)
                        .fixedSize(horizontal: false, vertical: true)
                }
            }
            if !activeHere.isEmpty { section("Active on this route", procedures: activeHere) }
            if !candidates.isEmpty { section("Candidates", procedures: candidates) }
            if !otherActive.isEmpty { section("Verified on another route", procedures: otherActive) }
            if !model.procedureLibrary.hints.isEmpty { hintSection }
            episodeSection
        }
    }

    private func section(_ title: String, procedures: [Procedure]) -> some View {
        VStack(alignment: .leading, spacing: 6) {
            Text(title).font(.caption.weight(.semibold)).foregroundStyle(.secondary)
                .accessibilityAddTraits(.isHeader)
            VStack(spacing: 0) {
                ForEach(procedures) { procedure in
                    procedureRow(procedure)
                    if procedure.id != procedures.last?.id { Divider().padding(.horizontal, 10) }
                }
            }
            .background(Theme.card, in: RoundedRectangle(cornerRadius: 10))
            .overlay(RoundedRectangle(cornerRadius: 10).stroke(Theme.hairline).allowsHitTesting(false))
        }
    }

    private func procedureRow(_ procedure: Procedure) -> some View {
        HStack(alignment: .firstTextBaseline, spacing: 8) {
            VStack(alignment: .leading, spacing: 3) {
                Text(procedure.intent).font(.callout).lineLimit(2)
                    .fixedSize(horizontal: false, vertical: true)
                Text(evidenceText(procedure)).font(.caption).foregroundStyle(.secondary)
                    .fixedSize(horizontal: false, vertical: true)
            }
            .frame(maxWidth: .infinity, alignment: .leading)
            menu(procedure)
        }
        .padding(10)
        .frame(maxWidth: .infinity, alignment: .leading)
    }

    private func evidenceText(_ procedure: Procedure) -> String {
        guard let verification = procedure.verification else {
            return "Needs \(ProcedureVerification.minimumReplayRuns) replays or your check"
        }
        if procedure.isVerified(on: route.continuationKey, fingerprint: fingerprint) {
            return "Verified on this route · \(verification.displayName)"
        }
        return "Verified elsewhere — run it here to verify again"
    }

    private func menu(_ procedure: Procedure) -> some View {
        Menu {
            if procedure.status == .candidate {
                Button("I ran it and it worked", systemImage: "checkmark.seal") {
                    change { try model.confirmProcedure(procedure.id, for: agent) }
                }
            }
            if procedure.status == .active {
                if activeHere.contains(where: { $0.id == procedure.id }) {
                    Button("Stop using here", systemImage: "pause.circle") {
                        change { try model.deactivateProcedure(procedure.id, for: agent) }
                    }
                } else if procedure.isVerified(on: route.continuationKey, fingerprint: fingerprint) {
                    Button("Use on this route", systemImage: "play.circle") {
                        change { try model.activateProcedure(procedure.id, for: agent) }
                    }
                } else {
                    // Evidence does not transfer between routes or app versions. This is the only way
                    // to make it usable here: a person runs it here and confirms the effect again.
                    Button("I ran it here — verify again", systemImage: "checkmark.seal") {
                        change { try model.confirmProcedure(procedure.id, for: agent) }
                    }
                }
                Button("Retire", systemImage: "archivebox", role: .destructive) {
                    change { try model.retireProcedure(procedure.id) }
                }
            }
        } label: {
            Image(systemName: "ellipsis").font(.callout)
                .accessibilityLabel("Procedure actions")
        }
        .menuStyle(.borderlessButton)
        .menuIndicator(.hidden)
        .fixedSize()
    }

    private var hintSection: some View {
        VStack(alignment: .leading, spacing: 6) {
            Text("Hints (unverified)").font(.caption.weight(.semibold)).foregroundStyle(.secondary)
                .accessibilityAddTraits(.isHeader)
            Text("Patterns from turns you marked as worked. A hint has no contract, so it is never run "
                 + "automatically and never served to the agent.")
                .font(.caption).foregroundStyle(.secondary)
                .fixedSize(horizontal: false, vertical: true)
            VStack(spacing: 0) {
                ForEach(model.procedureLibrary.hints) { hint in
                    hintRow(hint)
                    if hint.id != model.procedureLibrary.hints.last?.id { Divider().padding(.horizontal, 10) }
                }
            }
            .background(Theme.card, in: RoundedRectangle(cornerRadius: 10))
            .overlay(RoundedRectangle(cornerRadius: 10).stroke(Theme.hairline).allowsHitTesting(false))
        }
    }

    private func hintRow(_ hint: ProcedureHint) -> some View {
        HStack(alignment: .firstTextBaseline, spacing: 8) {
            VStack(alignment: .leading, spacing: 3) {
                Text(hint.intent).font(.callout).lineLimit(2)
                    .fixedSize(horizontal: false, vertical: true)
                Text("\(hint.verifiedSuccesses) of \(hint.attempts) turns verified · \(hint.steps.count) steps")
                    .font(.caption).foregroundStyle(.secondary)
            }
            .frame(maxWidth: .infinity, alignment: .leading)
            Menu {
                Button("Make a procedure…", systemImage: "square.and.arrow.down") {
                    draft = ProcedureDraft(intent: hint.intent,
                                           evidenceNote: "\(hint.verifiedSuccesses) verified turns")
                }
                Button("Forget", systemImage: "trash", role: .destructive) {
                    change { try model.forgetHint(hint.id) }
                }
            } label: {
                Image(systemName: "ellipsis").font(.callout)
                    .accessibilityLabel("Hint actions")
            }
            .menuStyle(.borderlessButton)
            .menuIndicator(.hidden)
            .fixedSize()
        }
        .padding(10)
        .frame(maxWidth: .infinity, alignment: .leading)
    }

    private var episodeSection: some View {
        let episodes = agent.recentEpisodes(limit: 3).reversed()
        return VStack(alignment: .leading, spacing: 6) {
            Text("Recent turns").font(.caption.weight(.semibold)).foregroundStyle(.secondary)
                .accessibilityAddTraits(.isHeader)
            if episodes.isEmpty {
                Text("No turns recorded on this agent yet.")
                    .font(.caption).foregroundStyle(.secondary)
            } else {
                VStack(spacing: 0) {
                    ForEach(Array(episodes)) { episode in
                        episodeRow(episode)
                        if episode.id != episodes.first?.id { Divider().padding(.horizontal, 10) }
                    }
                }
                .background(Theme.card, in: RoundedRectangle(cornerRadius: 10))
                .overlay(RoundedRectangle(cornerRadius: 10).stroke(Theme.hairline).allowsHitTesting(false))
            }
        }
    }

    private func episodeRow(_ episode: Episode) -> some View {
        VStack(alignment: .leading, spacing: 4) {
            Text(episode.task).font(.callout).lineLimit(2)
                .fixedSize(horizontal: false, vertical: true)
            HStack(spacing: 8) {
                Text(label(episode.outcome)).font(.caption).foregroundStyle(.secondary)
                Spacer(minLength: 0)
                if episode.outcome != .verifiedSuccess {
                    Button("It worked") { mark(episode, .verifiedSuccess) }
                        .buttonStyle(.link)
                }
                if episode.outcome != .failed {
                    Button("It failed") { mark(episode, .failed) }
                        .buttonStyle(.link)
                }
            }
            .font(.caption)
        }
        .padding(10)
        .frame(maxWidth: .infinity, alignment: .leading)
    }

    private func label(_ outcome: Episode.Outcome) -> String {
        switch outcome {
        case .verifiedSuccess: "Verified"
        case .failed: "Failed"
        case .unverified: "Ended, not verified"
        }
    }

    private func mark(_ episode: Episode, _ outcome: Episode.Outcome) {
        change { try agent.setEpisodeOutcome(outcome, id: episode.id) }
    }

    private func change(_ action: () throws -> Void) {
        do { try action() } catch { actionError = error.localizedDescription }
    }
}

private struct ProcedureEditor: View {
    @EnvironmentObject private var model: AppModel
    @EnvironmentObject private var agent: AgentSession
    @Environment(\.dismiss) private var dismiss
    @State private var draft: ProcedureDraft
    @State private var error: String?

    init(draft: ProcedureDraft) {
        _draft = State(initialValue: draft)
    }

    var body: some View {
        VStack(alignment: .leading, spacing: 10) {
            Text("New procedure").font(.headline)
            Text("A procedure is checked, not suggested. It needs an executable precondition, an executable "
                 + "postcondition, and a name for the way it fails.")
                .font(.caption).foregroundStyle(.secondary)
                .fixedSize(horizontal: false, vertical: true)
            field("What it is for", text: $draft.intent)
            field("Summary (optional)", text: $draft.summary)
            Text("Code or recipe").font(.caption).foregroundStyle(.secondary)
            TextEditor(text: $draft.code)
                .font(.system(.callout, design: .monospaced))
                .scrollContentBackground(.hidden)
                .padding(5)
                .frame(height: 96)
                .background(Theme.card, in: RoundedRectangle(cornerRadius: 7))
                .overlay(RoundedRectangle(cornerRadius: 7).stroke(Theme.hairline).allowsHitTesting(false))
            field("Precondition check", text: $draft.preconditionSummary)
            field("Precondition command (exits 0 when it holds)", text: $draft.preconditionCommand)
            field("Postcondition assert", text: $draft.postconditionSummary)
            field("Postcondition command (exits 0 when it held)", text: $draft.postconditionCommand)
            field("Failure signature", text: $draft.failureSignature)
            if let note = draft.evidenceNote {
                Text("From \(note).").font(.caption).foregroundStyle(.secondary)
            }
            if let error {
                Text(error).font(.caption).foregroundStyle(.red).fixedSize(horizontal: false, vertical: true)
            }
            HStack {
                Spacer()
                Button("Cancel") { dismiss() }.keyboardShortcut(.cancelAction)
                Button("Add") { save() }
                    .keyboardShortcut(.defaultAction)
                    .disabled(!isComplete)
            }
        }
        .padding(20)
        .frame(width: 470)
        .fixedSize(horizontal: false, vertical: true)
    }

    private var isComplete: Bool {
        [draft.intent, draft.code, draft.preconditionSummary, draft.preconditionCommand,
         draft.postconditionSummary, draft.postconditionCommand, draft.failureSignature]
            .allSatisfy { !$0.trimmingCharacters(in: .whitespacesAndNewlines).isEmpty }
    }

    private func field(_ title: String, text: Binding<String>) -> some View {
        VStack(alignment: .leading, spacing: 3) {
            Text(title).font(.caption).foregroundStyle(.secondary)
            TextField(title, text: text).labelsHidden().textFieldStyle(.roundedBorder)
        }
    }

    private func save() {
        do {
            try model.addProcedure(draft, for: agent)
            dismiss()
        } catch {
            self.error = error.localizedDescription
        }
    }
}
