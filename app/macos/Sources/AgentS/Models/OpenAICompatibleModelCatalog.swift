import AgentSCore
import CoreFoundation
import Foundation

/// Reads metadata for one model using the connection selected for that agent.
enum OpenAICompatibleModelCatalog {
    struct Metadata: Sendable {
        var limits = ModelTokenLimits()
        var acceptsImages: Bool?
    }

    private static let unknown = Metadata()
    private static let maxCatalogBytes = 8 << 20

    static func metadata(for config: OpenAICompatibleModel, apiKey: String) async -> Metadata {
        guard !apiKey.isEmpty, !Task.isCancelled else { return unknown }
        let url = config.baseURL.appendingPathComponent("models")
        var request = URLRequest(url: url, cachePolicy: .reloadIgnoringLocalCacheData, timeoutInterval: 8)
        request.setValue("Bearer \(apiKey)", forHTTPHeaderField: "Authorization")
        request.setValue("application/json", forHTTPHeaderField: "Accept")
        do {
            let (bytes, response) = try await session.bytes(for: request)
            defer { bytes.task.cancel() }
            guard let http = response as? HTTPURLResponse, http.statusCode == 200, http.url == url,
                  http.expectedContentLength <= Int64(maxCatalogBytes) else { return unknown }
            var data = Data()
            for try await byte in bytes {
                guard data.count < maxCatalogBytes else { return unknown }
                data.append(byte)
            }
            try Task.checkCancellation()
            return metadata(in: data, for: config.model)
        } catch {
            return unknown
        }
    }

    static func metadata(in data: Data, for model: String) -> Metadata {
        guard let object = (try? JSONSerialization.jsonObject(with: data)) as? [String: Any],
              let rows = object["data"] as? [Any] else { return unknown }
        let matches = rows.compactMap { $0 as? [String: Any] }.filter { row in
            (row["id"] as? String)?.utf8.elementsEqual(model.utf8) == true
        }
        guard matches.count == 1, let row = matches.first else { return unknown }

        // Compatible providers add fields to the basic /models response. If an endpoint
        // advertises more than one limit for the same dimension, use the smaller one.
        let spec = row["model_spec"] as? [String: Any] // Venice
        let provider = row["top_provider"] as? [String: Any] // OpenRouter
        let context = [
            row["context_length"], row["context_window"], row["max_model_len"],
            spec?["availableContextTokens"], provider?["context_length"],
        ].compactMap(positiveInteger)
            .filter { (try? ModelTokenLimits(contextTokens: $0).validate()) != nil }.min()
        let output = [
            row["max_completion_tokens"], row["max_output_tokens"],
            spec?["maxCompletionTokens"], provider?["max_completion_tokens"],
        ].compactMap(positiveInteger)
            .filter { (try? ModelTokenLimits(outputTokens: $0).validate()) != nil }.min()
        let architecture = row["architecture"] as? [String: Any]
        let visionMetadata = [
            ModelInputCapability.imageInput(in: row["input_modalities"] as? [String]),
            ModelInputCapability.imageInput(in: architecture?["input_modalities"] as? [String]),
        ].compactMap { $0 }
        let acceptsImages = visionMetadata.isEmpty ? nil : visionMetadata.allSatisfy { $0 }
        return Metadata(limits: ModelTokenLimits(contextTokens: context, outputTokens: output),
                        acceptsImages: acceptsImages)
    }

    private static func positiveInteger(_ value: Any?) -> Int? {
        guard let number = value as? NSNumber, CFGetTypeID(number) != CFBooleanGetTypeID(),
              let count = Int(exactly: number.doubleValue), count > 0 else { return nil }
        return count
    }

    private static let session: URLSession = {
        let config = URLSessionConfiguration.ephemeral
        config.httpShouldSetCookies = false
        config.httpCookieStorage = nil
        config.urlCredentialStorage = nil
        config.urlCache = nil
        config.timeoutIntervalForResource = 12
        return URLSession(configuration: config, delegate: NoRedirects(), delegateQueue: nil)
    }()

    private final class NoRedirects: NSObject, URLSessionTaskDelegate {
        func urlSession(_ session: URLSession, task: URLSessionTask, willPerformHTTPRedirection response: HTTPURLResponse,
                        newRequest request: URLRequest, completionHandler: @escaping @Sendable (URLRequest?) -> Void) {
            completionHandler(nil)
        }
    }
}
