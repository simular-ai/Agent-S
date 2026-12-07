import Foundation

public enum ProcedureError: LocalizedError, Equatable {
    case invalidCheck
    case missingContract
    case contractLimit
    case missingProbe
    case missingFailureSignature
    case invalidIntent
    case invalidCode
    case invalidParameter
    case duplicateProcedure
    case duplicateHint
    case libraryLimit
    case notFound
    case invalidStatusChange
    case unverifiedActivation
    case fingerprintMismatch
    case routeMismatch
    case unavailableRoute
    case activationLimit
    case invalidVerification

    public var errorDescription: String? {
        switch self {
        case .invalidCheck: "A check needs a short description and a command of at most \(ProcedureCheck.maxCommandBytes) bytes."
        case .missingContract: "A procedure needs at least one precondition and one postcondition."
        case .contractLimit: "A procedure contract holds up to \(ProcedureContract.maxChecks) checks and \(ProcedureContract.maxFailureSignatures) failure signatures."
        case .missingProbe: "A procedure needs an executable precondition probe and an executable postcondition assert."
        case .missingFailureSignature: "Name at least one failure signature so a miss is recognizable."
        case .invalidIntent: "Describe what the procedure is for in \(Procedure.maxIntentBytes) bytes or less."
        case .invalidCode: "Procedure code holds up to \(Procedure.maxCodeBytes) bytes."
        case .invalidParameter: "Procedure parameters need a short name and description."
        case .duplicateProcedure: "A procedure with the same intent and contract already exists."
        case .duplicateHint: "This pattern is already recorded as a hint."
        case .libraryLimit: "The procedure library is full."
        case .notFound: "That procedure is no longer in the library."
        case .invalidStatusChange: "That status change is not allowed. Retired procedures stay retired; add a new revision instead."
        case .unverifiedActivation: "A procedure needs three independent replays, or your confirmation, before it can be active."
        case .fingerprintMismatch: "The verification was recorded for a different environment."
        case .routeMismatch: "The verification was recorded on a different route."
        case .unavailableRoute: "Procedures need a known model and computer route."
        case .activationLimit: "This route already has \(ProcedureActivationManifest.maxActivationsPerRoute) active procedures."
        case .invalidVerification: "A verification needs a fingerprint and a positive result."
        }
    }
}

public enum ProcedureStatus: String, CaseIterable, Codable, Sendable {
    case candidate
    case active
    case retired

    public var displayName: String {
        switch self {
        case .candidate: "Candidate"
        case .active: "Active"
        case .retired: "Retired"
        }
    }
}

/// One probe: run `command` (or look at the screen) and check `summary` holds.
public struct ProcedureCheck: Equatable, Codable, Identifiable, Sendable {
    public enum Kind: String, CaseIterable, Codable, Sendable {
        case shell
        case screen
        case file
    }

    public static let maxSummaryBytes = 512
    public static let maxCommandBytes = 2_048

    public let id: UUID
    public let summary: String
    /// A command that exits 0 when the check passes. Nil for checks only a person or model can judge.
    public let command: String?
    public let kind: Kind

    public init(id: UUID = UUID(), summary: String, command: String? = nil, kind: Kind? = nil) throws {
        let summary = summary.trimmingCharacters(in: .whitespacesAndNewlines)
        guard !summary.isEmpty, summary.utf8.count <= Self.maxSummaryBytes else { throw ProcedureError.invalidCheck }
        let command = command?.trimmingCharacters(in: .whitespacesAndNewlines)
        if let command, command.isEmpty || command.utf8.count > Self.maxCommandBytes {
            throw ProcedureError.invalidCheck
        }
        self.id = id
        self.summary = summary
        self.command = command
        self.kind = kind ?? (command == nil ? .screen : .shell)
    }

    /// Re-check decoded values, so a hand-edited file cannot smuggle in an unchecked contract.
    public func validated() throws -> ProcedureCheck {
        try ProcedureCheck(id: id, summary: summary, command: command, kind: kind)
    }
}

/// The part of a procedure that makes it checked: entry probes, exit asserts, and named ways it fails.
public struct ProcedureContract: Equatable, Codable, Sendable {
    public static let maxChecks = 8
    public static let maxFailureSignatures = 6
    public static let maxSignatureBytes = 256

    public let preconditions: [ProcedureCheck]
    public let postconditions: [ProcedureCheck]
    public let failureSignatures: [String]

    public init(preconditions: [ProcedureCheck], postconditions: [ProcedureCheck],
                failureSignatures: [String]) throws {
        guard !preconditions.isEmpty, !postconditions.isEmpty else { throw ProcedureError.missingContract }
        guard preconditions.count <= Self.maxChecks, postconditions.count <= Self.maxChecks else {
            throw ProcedureError.contractLimit
        }
        let signatures = failureSignatures.map { $0.trimmingCharacters(in: .whitespacesAndNewlines) }
            .filter { !$0.isEmpty }
        guard !signatures.isEmpty else { throw ProcedureError.missingFailureSignature }
        guard signatures.count <= Self.maxFailureSignatures,
              signatures.allSatisfy({ $0.utf8.count <= Self.maxSignatureBytes }) else {
            throw ProcedureError.contractLimit
        }
        // A contract that cannot be executed is a hint. Keep the distinction mechanical.
        guard preconditions.contains(where: { $0.command != nil }),
              postconditions.contains(where: { $0.command != nil }) else {
            throw ProcedureError.missingProbe
        }
        self.preconditions = preconditions
        self.postconditions = postconditions
        self.failureSignatures = signatures
    }

    private enum CodingKeys: String, CodingKey { case preconditions, postconditions, failureSignatures }

    public init(from decoder: any Decoder) throws {
        let values = try decoder.container(keyedBy: CodingKeys.self)
        let preconditions = try values.decode([ProcedureCheck].self, forKey: .preconditions)
        let postconditions = try values.decode([ProcedureCheck].self, forKey: .postconditions)
        try self.init(preconditions: try preconditions.map { try $0.validated() },
                      postconditions: try postconditions.map { try $0.validated() },
                      failureSignatures: try values.decode([String].self, forKey: .failureSignatures))
    }
}

public struct ProcedureParameter: Equatable, Codable, Identifiable, Sendable {
    public static let maxNameBytes = 64
    public static let maxDescriptionBytes = 512

    public var id: String { name }
    public let name: String
    public let description: String
    public let isRequired: Bool

    public init(name: String, description: String, isRequired: Bool = true) throws {
        let name = name.trimmingCharacters(in: .whitespacesAndNewlines)
        let description = description.trimmingCharacters(in: .whitespacesAndNewlines)
        guard !name.isEmpty, name.utf8.count <= Self.maxNameBytes,
              !description.isEmpty, description.utf8.count <= Self.maxDescriptionBytes else {
            throw ProcedureError.invalidParameter
        }
        self.name = name
        self.description = description
        self.isRequired = isRequired
    }
}

/// Where a procedure came from. Episode references are what a reviewer re-runs.
public struct ProcedureProvenance: Equatable, Codable, Sendable {
    public enum Origin: String, Codable, Sendable {
        case manual
        case mined
        case imported
    }

    public static let maxEpisodeIDs = 12

    public let origin: Origin
    public let episodeIDs: [UUID]
    public let hintID: UUID?
    public let createdAt: Date

    public init(origin: Origin, episodeIDs: [UUID] = [], hintID: UUID? = nil,
                createdAt: Date = .now) throws {
        guard episodeIDs.count <= Self.maxEpisodeIDs else { throw ProcedureError.invalidVerification }
        self.origin = origin
        self.episodeIDs = episodeIDs
        self.hintID = hintID
        self.createdAt = createdAt
    }
}

/// The evidence that lets a candidate become active on one route, in one environment.
///
/// Evidence is bound to both halves of the context it was gathered in: the route (privacy, harness,
/// provider, computer, model and endpoint, i.e. `AgentMemoryRoute.continuationKey`) and the
/// environment fingerprint (app version, harness, computer). Passing a check on one route is not
/// evidence for another route, and passing it in one app version is not evidence in the next.
public struct ProcedureVerification: Equatable, Codable, Sendable {
    public static let minimumReplayRuns = 3

    /// Independent replays that saw the postcondition hold.
    public let runs: Int
    /// The user ran it and confirmed the effect. A person is an independent verifier; the agent is not.
    public let isUserConfirmed: Bool
    public let fingerprint: String
    /// The route the evidence was gathered on. Activation and recall must match it exactly.
    public let routeKey: String
    public let verifiedAt: Date
    public let episodeIDs: [UUID]

    public init(runs: Int = 0, isUserConfirmed: Bool = false, fingerprint: String, routeKey: String,
                verifiedAt: Date = .now, episodeIDs: [UUID] = []) throws {
        let fingerprint = fingerprint.trimmingCharacters(in: .whitespacesAndNewlines)
        let routeKey = routeKey.trimmingCharacters(in: .whitespacesAndNewlines)
        guard !fingerprint.isEmpty, runs >= 0, runs <= 1_000_000,
              episodeIDs.count <= ProcedureProvenance.maxEpisodeIDs,
              runs >= Self.minimumReplayRuns || isUserConfirmed else {
            throw ProcedureError.invalidVerification
        }
        guard !routeKey.isEmpty else { throw ProcedureError.unavailableRoute }
        self.runs = runs
        self.isUserConfirmed = isUserConfirmed
        self.fingerprint = fingerprint
        self.routeKey = routeKey
        self.verifiedAt = verifiedAt
        self.episodeIDs = episodeIDs
    }

    public var isSufficient: Bool { runs >= Self.minimumReplayRuns || isUserConfirmed }

    /// Whether this evidence covers exactly one route in one environment.
    public func covers(routeKey: String, fingerprint: String) -> Bool {
        isSufficient && self.routeKey == routeKey && self.fingerprint == fingerprint
    }

    public var displayName: String {
        if isUserConfirmed { return "Confirmed by you" }
        return "\(runs) verified replays"
    }
}

/// A checked, named, parameterized unit that the model may run without re-deriving it.
public struct Procedure: Equatable, Codable, Identifiable, Sendable {
    public static let currentVersion = 1
    public static let maxIntentBytes = 512
    public static let maxSummaryBytes = 1_024
    public static let maxCodeBytes = 16_384
    public static let maxParameters = 8

    public let version: Int
    public let id: UUID
    public private(set) var intent: String
    public private(set) var summary: String
    public private(set) var parameters: [ProcedureParameter]
    public private(set) var code: String
    public private(set) var contract: ProcedureContract
    public private(set) var status: ProcedureStatus
    /// The environment the contract was written against, e.g. an app version plus a computer.
    public private(set) var fingerprint: String
    public private(set) var verification: ProcedureVerification?
    public private(set) var provenance: ProcedureProvenance
    public private(set) var updatedAt: Date

    public init(id: UUID = UUID(), intent: String, summary: String = "", parameters: [ProcedureParameter] = [],
                code: String, contract: ProcedureContract, fingerprint: String,
                provenance: ProcedureProvenance, status: ProcedureStatus = .candidate,
                verification: ProcedureVerification? = nil, now: Date = .now) throws {
        let intent = intent.trimmingCharacters(in: .whitespacesAndNewlines)
        let summary = summary.trimmingCharacters(in: .whitespacesAndNewlines)
        let code = code.trimmingCharacters(in: .whitespacesAndNewlines)
        let fingerprint = fingerprint.trimmingCharacters(in: .whitespacesAndNewlines)
        guard !intent.isEmpty, intent.utf8.count <= Self.maxIntentBytes else { throw ProcedureError.invalidIntent }
        guard summary.utf8.count <= Self.maxSummaryBytes else { throw ProcedureError.invalidIntent }
        guard !code.isEmpty, code.utf8.count <= Self.maxCodeBytes else { throw ProcedureError.invalidCode }
        guard !fingerprint.isEmpty else { throw ProcedureError.fingerprintMismatch }
        guard parameters.count <= Self.maxParameters else { throw ProcedureError.invalidParameter }
        guard status != .active || verification?.isSufficient == true else { throw ProcedureError.unverifiedActivation }
        self.version = Self.currentVersion
        self.id = id
        self.intent = intent
        self.summary = summary
        self.parameters = parameters
        self.code = code
        self.contract = contract
        self.status = status
        self.fingerprint = fingerprint
        self.verification = verification
        self.provenance = provenance
        self.updatedAt = now
    }

    private enum CodingKeys: String, CodingKey {
        case version, id, intent, summary, parameters, code, contract, status, fingerprint,
             verification, provenance, updatedAt
    }

    public init(from decoder: any Decoder) throws {
        let values = try decoder.container(keyedBy: CodingKeys.self)
        let version = try values.decode(Int.self, forKey: .version)
        guard version == Self.currentVersion else {
            throw DecodingError.dataCorruptedError(forKey: .version, in: values,
                                                   debugDescription: "Unsupported procedure version.")
        }
        try self.init(id: try values.decode(UUID.self, forKey: .id),
                      intent: try values.decode(String.self, forKey: .intent),
                      summary: try values.decode(String.self, forKey: .summary),
                      parameters: try values.decode([ProcedureParameter].self, forKey: .parameters),
                      code: try values.decode(String.self, forKey: .code),
                      contract: try values.decode(ProcedureContract.self, forKey: .contract),
                      fingerprint: try values.decode(String.self, forKey: .fingerprint),
                      provenance: try values.decode(ProcedureProvenance.self, forKey: .provenance),
                      status: try values.decode(ProcedureStatus.self, forKey: .status),
                      verification: try values.decodeIfPresent(ProcedureVerification.self, forKey: .verification),
                      now: try values.decode(Date.self, forKey: .updatedAt))
    }

    /// Status and evidence only change together, through the library's gates. Re-verifying an active
    /// procedure moves its fingerprint forward; a retired one can only come back as a new revision.
    public mutating func verified(_ verification: ProcedureVerification, now: Date = .now) throws -> Bool {
        guard status != .retired else { throw ProcedureError.invalidStatusChange }
        guard verification.isSufficient else { throw ProcedureError.unverifiedActivation }
        guard verification.fingerprint != fingerprint || self.verification != verification else { return false }
        self.verification = verification
        fingerprint = verification.fingerprint
        status = .active
        updatedAt = now
        return true
    }

    public mutating func retire(now: Date = .now) -> Bool {
        guard status != .retired else { return false }
        status = .retired
        updatedAt = now
        return true
    }

    /// Whether this procedure carries sufficient evidence for exactly this route and environment.
    /// A verified procedure is still only usable where it was verified; there is no global trust.
    public func isVerified(on routeKey: String, fingerprint: String) -> Bool {
        guard let verification = verification,
              verification.covers(routeKey: routeKey, fingerprint: fingerprint) else { return false }
        // The authored environment and the evidence must agree, so a hand-edited file cannot split them.
        return self.fingerprint == fingerprint
    }

    /// The gate every activation goes through. It re-checks the evidence rather than trusting a caller,
    /// which is what keeps a stale or hand-written lockfile from lending a procedure to another route.
    public func requireVerified(on routeKey: String, fingerprint: String) throws {
        guard let verification = verification, verification.isSufficient else {
            throw ProcedureError.unverifiedActivation
        }
        guard verification.routeKey == routeKey else { throw ProcedureError.routeMismatch }
        guard verification.fingerprint == fingerprint, fingerprint == self.fingerprint else {
            throw ProcedureError.fingerprintMismatch
        }
    }

    /// The intent plus the contract, in one comparable string, for near-duplicate detection.
    public var identity: String {
        let checks = (contract.preconditions + contract.postconditions)
            .map { "\($0.kind.rawValue):\($0.summary):\($0.command ?? "")" }
            .joined(separator: "\u{1F}")
        return "\(intent)\u{1E}\(checks)\u{1E}\(contract.failureSignatures.joined(separator: "\u{1F}"))"
    }
}

/// What the miner learns from raw episodes. It is deliberately *not* a procedure: no contract, no authority.
public struct ProcedureHint: Equatable, Codable, Identifiable, Sendable {
    public static let currentVersion = 1
    public static let maxIntentBytes = Procedure.maxIntentBytes
    public static let maxStepSummaryBytes = 256
    public static let maxSteps = 40
    public static let maxEpisodeIDs = 6

    public struct Step: Equatable, Codable, Sendable {
        public let tool: String
        public let summary: String

        public init(tool: String, summary: String) {
            self.tool = tool
            self.summary = String(summary.prefix(ProcedureHint.maxStepSummaryBytes))
        }
    }

    public let version: Int
    public let id: UUID
    public let signature: String
    public let intent: String
    public let steps: [Step]
    public let verifiedSuccesses: Int
    public let attempts: Int
    public let episodeIDs: [UUID]
    public let fingerprint: String
    public let createdAt: Date

    public init(id: UUID = UUID(), signature: String, intent: String, steps: [Step],
                verifiedSuccesses: Int, attempts: Int, episodeIDs: [UUID], fingerprint: String,
                createdAt: Date = .now) throws {
        let intent = intent.trimmingCharacters(in: .whitespacesAndNewlines)
        guard !signature.isEmpty, !intent.isEmpty, intent.utf8.count <= Self.maxIntentBytes,
              steps.count <= Self.maxSteps, steps.count >= 2,
              verifiedSuccesses >= 0, attempts >= verifiedSuccesses,
              episodeIDs.count <= Self.maxEpisodeIDs, !fingerprint.isEmpty else {
            throw ProcedureError.invalidIntent
        }
        self.version = Self.currentVersion
        self.id = id
        self.signature = signature
        self.intent = intent
        self.steps = steps
        self.verifiedSuccesses = verifiedSuccesses
        self.attempts = attempts
        self.episodeIDs = episodeIDs
        self.fingerprint = fingerprint
        self.createdAt = createdAt
    }

    private enum CodingKeys: String, CodingKey {
        case version, id, signature, intent, steps, verifiedSuccesses, attempts, episodeIDs,
             fingerprint, createdAt
    }

    public init(from decoder: any Decoder) throws {
        let values = try decoder.container(keyedBy: CodingKeys.self)
        let version = try values.decode(Int.self, forKey: .version)
        guard version == Self.currentVersion else {
            throw DecodingError.dataCorruptedError(forKey: .version, in: values,
                                                   debugDescription: "Unsupported hint version.")
        }
        try self.init(id: try values.decode(UUID.self, forKey: .id),
                      signature: try values.decode(String.self, forKey: .signature),
                      intent: try values.decode(String.self, forKey: .intent),
                      steps: try values.decode([Step].self, forKey: .steps),
                      verifiedSuccesses: try values.decode(Int.self, forKey: .verifiedSuccesses),
                      attempts: try values.decode(Int.self, forKey: .attempts),
                      episodeIDs: try values.decode([UUID].self, forKey: .episodeIDs),
                      fingerprint: try values.decode(String.self, forKey: .fingerprint),
                      createdAt: try values.decode(Date.self, forKey: .createdAt))
    }
}

/// The fingerprints a procedure is valid against. App version and computer move; a new key retires recall.
public struct ProcedureEnvironment: Equatable, Codable, Sendable {
    public let appVersion: String
    public let harness: Harness?
    public let computer: CloudComputer?

    public init(appVersion: String, harness: Harness? = nil, computer: CloudComputer? = nil) {
        self.appVersion = appVersion
        self.harness = harness
        self.computer = computer
    }

    public var fingerprint: String {
        [appVersion, harness?.rawValue ?? "-", computer?.rawValue ?? "-"].joined(separator: "/")
    }
}
