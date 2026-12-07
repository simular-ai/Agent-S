import Foundation
import AgentSCore

/// What the editor collects before a procedure exists. A draft is not a procedure: the library only
/// accepts it once a contract (precondition probe, postcondition assert, failure signature) is complete.
struct ProcedureDraft: Identifiable, Equatable {
    var id = UUID()
    var intent = ""
    var summary = ""
    var code = ""
    var preconditionSummary = ""
    var preconditionCommand = ""
    var postconditionSummary = ""
    var postconditionCommand = ""
    var failureSignature = ""
    var evidenceNote: String?
}
