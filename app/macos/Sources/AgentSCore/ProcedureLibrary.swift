import Foundation

/// The shared, versioned library. Every agent reads the same procedures and keeps its own lockfile of
/// which ones it may use (see `ProcedureActivationManifest`).
public struct ProcedureLibrary: Equatable, Codable, Sendable {
    public static let currentVersion = 1
    public static let maxProcedures = 200
    public static let maxHints = 120

    public let version: Int
    public private(set) var revision: UUID
    public private(set) var procedures: [Procedure]
    public private(set) var hints: [ProcedureHint]

    public init() {
        version = Self.currentVersion
        revision = UUID()
        procedures = []
        hints = []
    }

    private enum CodingKeys: String, CodingKey { case version, revision, procedures, hints }

    public init(from decoder: any Decoder) throws {
        let values = try decoder.container(keyedBy: CodingKeys.self)
        let version = try values.decode(Int.self, forKey: .version)
        guard version == Self.currentVersion else {
            throw DecodingError.dataCorruptedError(forKey: .version, in: values,
                                                   debugDescription: "Unsupported procedure library version.")
        }
        let procedures = try values.decode([Procedure].self, forKey: .procedures)
        let hints = try values.decode([ProcedureHint].self, forKey: .hints)
        guard procedures.count <= Self.maxProcedures, hints.count <= Self.maxHints,
              Set(procedures.map(\.id)).count == procedures.count,
              Set(hints.map(\.id)).count == hints.count else {
            throw DecodingError.dataCorruptedError(forKey: .procedures, in: values,
                                                   debugDescription: "Invalid procedure library.")
        }
        self.version = version
        self.revision = try values.decode(UUID.self, forKey: .revision)
        self.procedures = procedures
        self.hints = hints
    }

    public func procedure(id: UUID) -> Procedure? {
        procedures.first { $0.id == id }
    }

    public func hint(id: UUID) -> ProcedureHint? {
        hints.first { $0.id == id }
    }

    public func hint(signature: String) -> ProcedureHint? {
        hints.first { $0.signature == signature }
    }

    /// Procedures the route may consider: active in the library and not retired.
    public func activeProcedures() -> [Procedure] {
        procedures.filter { $0.status == .active }
    }

    @discardableResult
    public mutating func add(_ procedure: Procedure) throws -> Bool {
        guard !procedures.contains(where: { $0.identity == procedure.identity }) else {
            throw ProcedureError.duplicateProcedure
        }
        guard procedures.count < Self.maxProcedures else { throw ProcedureError.libraryLimit }
        procedures.append(procedure)
        revision = UUID()
        return true
    }

    /// Promote a candidate with independent evidence. The library refuses unverified promotions.
    @discardableResult
    public mutating func verify(id: UUID, with verification: ProcedureVerification,
                                now: Date = .now) throws -> Bool {
        guard let index = procedures.firstIndex(where: { $0.id == id }) else { throw ProcedureError.notFound }
        guard try procedures[index].verified(verification, now: now) else { return false }
        revision = UUID()
        return true
    }

    @discardableResult
    public mutating func retire(id: UUID, now: Date = .now) throws -> Bool {
        guard let index = procedures.firstIndex(where: { $0.id == id }) else { throw ProcedureError.notFound }
        guard procedures[index].retire(now: now) else { return false }
        revision = UUID()
        return true
    }

    @discardableResult
    public mutating func addHint(_ hint: ProcedureHint) throws -> Bool {
        guard !hints.contains(where: { $0.signature == hint.signature }) else { throw ProcedureError.duplicateHint }
        guard hints.count < Self.maxHints else { throw ProcedureError.libraryLimit }
        hints.append(hint)
        revision = UUID()
        return true
    }

    @discardableResult
    public mutating func forgetHint(id: UUID) -> Bool {
        guard hints.contains(where: { $0.id == id }) else { return false }
        hints.removeAll { $0.id == id }
        revision = UUID()
        return true
    }

    @discardableResult
    public mutating func forget(id: UUID) -> Bool {
        guard procedures.contains(where: { $0.id == id }) else { return false }
        procedures.removeAll { $0.id == id }
        revision = UUID()
        return true
    }
}

/// A procedure activated for one agent on one route. The fingerprint pins it to the environment its
/// evidence was gathered in; the route is checked against the verification too, so a different app
/// version, computer or route silently stops recall until the procedure is verified there.
public struct ProcedureActivation: Equatable, Codable, Sendable {
    public let procedureID: UUID
    public let continuationKey: String
    public let fingerprint: String
    public let activatedAt: Date

    public init(procedureID: UUID, continuationKey: String, fingerprint: String, activatedAt: Date = .now) {
        self.procedureID = procedureID
        self.continuationKey = continuationKey
        self.fingerprint = fingerprint
        self.activatedAt = activatedAt
    }
}

public struct ProcedureActivationManifest: Equatable, Codable, Sendable {
    public static let currentVersion = 1
    public static let maxActivationsPerRoute = 32

    public let version: Int
    public private(set) var revision: UUID
    public private(set) var activations: [ProcedureActivation]

    public init() {
        version = Self.currentVersion
        revision = UUID()
        activations = []
    }

    private enum CodingKeys: String, CodingKey { case version, revision, activations }

    public init(from decoder: any Decoder) throws {
        let values = try decoder.container(keyedBy: CodingKeys.self)
        let version = try values.decode(Int.self, forKey: .version)
        guard version == Self.currentVersion else {
            throw DecodingError.dataCorruptedError(forKey: .version, in: values,
                                                   debugDescription: "Unsupported procedure activation version.")
        }
        let activations = try values.decode([ProcedureActivation].self, forKey: .activations)
        let keys = Set(activations.map { "\($0.procedureID)/\($0.continuationKey)" })
        guard keys.count == activations.count else {
            throw DecodingError.dataCorruptedError(forKey: .activations, in: values,
                                                   debugDescription: "Duplicate procedure activations.")
        }
        self.version = version
        self.revision = try values.decode(UUID.self, forKey: .revision)
        self.activations = activations
    }

    public func isActive(procedureID: UUID, continuationKey: String, fingerprint: String) -> Bool {
        activations.contains {
            $0.procedureID == procedureID && $0.continuationKey == continuationKey && $0.fingerprint == fingerprint
        }
    }

    public func activation(procedureID: UUID, continuationKey: String) -> ProcedureActivation? {
        activations.first { $0.procedureID == procedureID && $0.continuationKey == continuationKey }
    }

    /// Activate a procedure for one route. The procedure's own evidence must cover that route and that
    /// environment; a lockfile entry can never be the first time the two are compared.
    @discardableResult
    public mutating func activate(_ procedure: Procedure, continuationKey: String,
                                  fingerprint: String, now: Date = .now) throws -> Bool {
        guard !continuationKey.isEmpty, !fingerprint.isEmpty else { throw ProcedureError.unavailableRoute }
        try procedure.requireVerified(on: continuationKey, fingerprint: fingerprint)
        return try activateUnchecked(procedureID: procedure.id, continuationKey: continuationKey,
                                     fingerprint: fingerprint, now: now)
    }

    @discardableResult
    private mutating func activateUnchecked(procedureID: UUID, continuationKey: String,
                                            fingerprint: String, now: Date = .now) throws -> Bool {
        guard !continuationKey.isEmpty, !fingerprint.isEmpty else { throw ProcedureError.unavailableRoute }
        if let existing = activation(procedureID: procedureID, continuationKey: continuationKey) {
            guard existing.fingerprint != fingerprint else { return false }
            // A newer environment re-activates the same procedure in place.
            activations.removeAll { $0.procedureID == procedureID && $0.continuationKey == continuationKey }
        }
        let count = activations.filter { $0.continuationKey == continuationKey }.count
        guard count < Self.maxActivationsPerRoute else { throw ProcedureError.activationLimit }
        activations.append(ProcedureActivation(procedureID: procedureID, continuationKey: continuationKey,
                                               fingerprint: fingerprint, activatedAt: now))
        revision = UUID()
        return true
    }

    @discardableResult
    public mutating func deactivate(procedureID: UUID, continuationKey: String) -> Bool {
        let count = activations.count
        activations.removeAll { $0.procedureID == procedureID && $0.continuationKey == continuationKey }
        guard activations.count != count else { return false }
        revision = UUID()
        return true
    }

    /// Drop activations that no longer match the current environment for one route.
    @discardableResult
    public mutating func prune(continuationKey: String, keeping fingerprint: String) -> Bool {
        let count = activations.count
        activations.removeAll { $0.continuationKey == continuationKey && $0.fingerprint != fingerprint }
        guard activations.count != count else { return false }
        revision = UUID()
        return true
    }
}
