import Foundation

/// Reads and writes PendingShare data to the App Group shared container, with
/// automatic runtime fallback for ESign (全能签) / ordinary-certificate self-signed builds.
/// Compiled into both the main app target and the Share Extension target.
enum SharedContainerStore {
    static let appGroupID = "group.com.openminis.app"

    private static let pendingShareKey = "pendingShare"

    /// Parses `embedded.mobileprovision` (when present on device builds) so self-signed
    /// builds using an ordinary certificate can discover their actual signed App Groups
    /// and avoid calling unentitled CloudKit containers (`CKContainer` throws an ObjC
    /// `NSException` when unentitled).
    private static let embeddedEntitlements: [String: Any]? = {
        guard let url = Bundle.main.url(forResource: "embedded", withExtension: "mobileprovision"),
              let raw = try? Data(contentsOf: url),
              let startRange = raw.range(of: Data("<?xml".utf8)),
              let endRange = raw.range(of: Data("</plist>".utf8)),
              startRange.lowerBound < endRange.upperBound else {
            return nil
        }
        let plistData = raw.subdata(in: startRange.lowerBound..<endRange.upperBound)
        guard let plist = try? PropertyListSerialization.propertyList(from: plistData, options: [], format: nil) as? [String: Any] else {
            return nil
        }
        return plist["Entitlements"] as? [String: Any]
    }()

    /// Resolves the active App Group identifier if the current signature grants one:
    /// 1. `group.com.openminis.app`
    /// 2. `group.<Bundle.main.bundleIdentifier>` (when ESign rewrites Bundle ID with matching group)
    /// 3. Any `group.*` entitlement granted inside `embedded.mobileprovision`
    /// Returns `nil` when signed with an ordinary certificate without App Group capability.
    static let resolvedAppGroupID: String? = {
        let fm = FileManager.default
        var candidates: [String] = [appGroupID]
        if let bundleID = Bundle.main.bundleIdentifier, !bundleID.isEmpty {
            let derived = "group.\(bundleID)"
            if !candidates.contains(derived) {
                candidates.append(derived)
            }
        }
        if let groups = embeddedEntitlements?["com.apple.security.application-groups"] as? [String] {
            for g in groups where !g.isEmpty && !candidates.contains(g) {
                candidates.append(g)
            }
        }
        for group in candidates {
            if fm.containerURL(forSecurityApplicationGroupIdentifier: group) != nil {
                return group
            }
        }
        return nil
    }()

    /// True when the running binary has a real accessible iOS App Group container.
    static var hasRealAppGroup: Bool {
        resolvedAppGroupID != nil
    }

    /// True when `MinisFileProvider.appex` is bundled inside `PlugIns/`.
    static var hasBundledFileProviderExtension: Bool {
        guard let pluginsURL = Bundle.main.builtInPlugInsURL else { return false }
        let fpURL = pluginsURL.appendingPathComponent("MinisFileProvider.appex")
        return FileManager.default.fileExists(atPath: fpURL.path)
    }

    /// Returns a guaranteed-writable root directory for App-Group-backed storage:
    /// the real App Group container when entitled, or `Library/Application Support/MinisGroupFallback`
    /// inside the app sandbox when self-signed with an ordinary certificate without App Groups.
    static let resolvedContainerURL: URL = {
        let fm = FileManager.default
        if let gid = resolvedAppGroupID,
           let url = fm.containerURL(forSecurityApplicationGroupIdentifier: gid) {
            return url
        }
        let appSupport = fm.urls(for: .applicationSupportDirectory, in: .userDomainMask).first
            ?? fm.urls(for: .libraryDirectory, in: .userDomainMask)[0]
        let fallback = appSupport.appendingPathComponent("MinisGroupFallback", isDirectory: true)
        try? fm.createDirectory(at: fallback, withIntermediateDirectories: true)
        return fallback
    }()

    /// True when the current build is entitled to instantiate `CKContainer(identifier:)`.
    /// When `embedded.mobileprovision` is present (sideloaded / ESign / Ad-Hoc / Dev builds)
    /// and lacks the CloudKit container entitlement, returns `false` so CloudKit is never
    /// touched and cannot raise an uncatchable `NSException`.
    static func isICloudContainerEntitled(identifier: String = "iCloud.com.openminis.app") -> Bool {
        guard let ent = embeddedEntitlements else {
            // Simulator or App Store distribution (where embedded.mobileprovision is stripped).
            return true
        }
        let containers = ent["com.apple.developer.icloud-container-identifiers"] as? [String] ?? []
        let services = ent["com.apple.developer.icloud-services"] as? [String] ?? []
        let hasCloudKit = services.contains { $0.caseInsensitiveCompare("CloudKit") == .orderedSame }
        return hasCloudKit && containers.contains(identifier)
    }

    static var sharedDefaults: UserDefaults? {
        if let gid = resolvedAppGroupID, let suite = UserDefaults(suiteName: gid) {
            return suite
        }
        return .standard
    }

    /// Directory in the shared container for transferring attachment files.
    static var sharedFileDirectory: URL? {
        resolvedContainerURL.appendingPathComponent("ShareExtension", isDirectory: true)
    }

    // MARK: - Write (called by Share Extension)

    static func savePendingShare(_ share: PendingShare) {
        guard let defaults = sharedDefaults else { return }
        let encoder = JSONEncoder()
        encoder.dateEncodingStrategy = .iso8601
        if let data = try? encoder.encode(share) {
            defaults.set(data, forKey: pendingShareKey)
            defaults.synchronize()
        }
    }

    // MARK: - Read & Consume (called by main app)

    static func loadPendingShare() -> PendingShare? {
        guard let defaults = sharedDefaults,
              let data = defaults.data(forKey: pendingShareKey) else { return nil }
        let decoder = JSONDecoder()
        decoder.dateDecodingStrategy = .iso8601
        return try? decoder.decode(PendingShare.self, from: data)
    }

    static func clearPendingShare() {
        sharedDefaults?.removeObject(forKey: pendingShareKey)
        sharedDefaults?.synchronize()
    }

    /// Remove all files from the shared transfer directory.
    static func cleanSharedFiles() {
        guard let dir = sharedFileDirectory else { return }
        let fm = FileManager.default
        if let files = try? fm.contentsOfDirectory(at: dir, includingPropertiesForKeys: nil) {
            for file in files {
                try? fm.removeItem(at: file)
            }
        }
    }
}
