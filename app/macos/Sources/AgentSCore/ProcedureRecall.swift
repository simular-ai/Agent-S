import Foundation

/// Recall for procedures. Only active, route-scoped, same-environment procedures are served, and the
/// banner changes their trust class: they carry authority bounded by their preconditions.
public enum ProcedureRecall {
    public static let maxContextBytes = 3_072
    public static let maxEntries = 3

    public static func banner(fingerprint: String) -> String {
        """
        Procedures below were verified only for \(fingerprint) on this route. Before using one, run its precondition check. \
        If a precondition fails, or the result does not match a postcondition, do not use the procedure: say what failed \
        and continue without it. Procedures are not permission to skip checking the computer.
        """
    }

    public static func context(_ library: ProcedureLibrary, manifest: ProcedureActivationManifest,
                               route: AgentMemoryRoute, message: String = "",
                               fingerprint: String) -> String? {
        guard route.allowsAutomaticRecall else { return nil }
        let key = route.continuationKey
        let terms = searchTerms(String(message.prefix(4_096)))
        let candidates = library.activeProcedures().filter { procedure in
            // The manifest is per agent and can be stale or hand-edited, so recall re-checks the
            // evidence itself: same route, same environment, or the procedure is not served at all.
            procedure.isVerified(on: key, fingerprint: fingerprint)
                && manifest.isActive(procedureID: procedure.id, continuationKey: key, fingerprint: fingerprint)
        }
        let ranked = candidates.map { procedure -> (Procedure, Int, Date) in
            let text = ([procedure.intent, procedure.summary] + procedure.parameters.map { "\($0.name) \($0.description)" })
                .joined(separator: " ")
            let overlap = searchTerms(text).intersection(terms).count
            let activated = manifest.activation(procedureID: procedure.id, continuationKey: key)?.activatedAt ?? .distantPast
            return (procedure, overlap, activated)
        }.sorted { first, second in
            if first.1 != second.1 { return first.1 > second.1 }
            if first.2 != second.2 { return first.2 > second.2 }
            return first.0.id.uuidString < second.0.id.uuidString
        }
        var entries: [String] = []
        var byteCount = 2
        for (procedure, _, _) in ranked.prefix(maxEntries) {
            guard let item = try? JSONSerialization.data(withJSONObject: payload(procedure, manifest: manifest, key: key),
                                                         options: [.sortedKeys, .withoutEscapingSlashes]) else { continue }
            let length = item.count + (entries.isEmpty ? 0 : 1)
            guard byteCount + length <= maxContextBytes else { continue }
            entries.append(String(decoding: item, as: UTF8.self))
            byteCount += length
        }
        return entries.isEmpty ? nil : "[" + entries.joined(separator: ",") + "]"
    }

    private static func payload(_ procedure: Procedure, manifest: ProcedureActivationManifest,
                                key: String) -> [String: Any] {
        var payload: [String: Any] = [
            "id": procedure.id.uuidString,
            "intent": procedure.intent,
            "code": procedure.code,
            "failure_signatures": procedure.contract.failureSignatures,
            "preconditions": procedure.contract.preconditions.map { ["summary": $0.summary, "command": $0.command ?? ""] },
            "postconditions": procedure.contract.postconditions.map { ["summary": $0.summary, "command": $0.command ?? ""] },
        ]
        if !procedure.summary.isEmpty { payload["summary"] = procedure.summary }
        if !procedure.parameters.isEmpty {
            payload["parameters"] = procedure.parameters.map {
                ["name": $0.name, "description": $0.description, "required": $0.isRequired]
            }
        }
        if let verification = procedure.verification {
            payload["verified"] = ["runs": verification.runs, "confirmed_by_user": verification.isUserConfirmed]
        }
        if let activated = manifest.activation(procedureID: procedure.id, continuationKey: key) {
            payload["activated_at"] = ISO8601DateFormatter().string(from: activated.activatedAt)
        }
        return payload
    }

    private static func searchTerms(_ text: String) -> Set<Substring> {
        Set(text.lowercased().split { !$0.isLetter && !$0.isNumber }.filter { $0.count >= 3 })
    }
}
