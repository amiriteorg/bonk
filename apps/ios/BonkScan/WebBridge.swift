import UIKit
import WebKit

/// Owns the WKWebView that runs the playground, serves it from the app bundle
/// through the `bonk://app/` scheme, and carries messages both ways.
@MainActor
final class WebBridge: NSObject, WKScriptMessageHandler, WKNavigationDelegate {
    let webView: WKWebView
    let store: FrameStore

    var onReady: () -> Void = {}
    var onStats: (_ surfels: Int, _ frames: Int) -> Void = { _, _ in }
    var onError: (String) -> Void = { _ in }
    var onFinished: () -> Void = {}
    /// Full-detail pass after Finish: a status line for the HUD (nil = nothing to show).
    var onSharpen: (String?) -> Void = { _ in }
    var onClassify: ([ClassifyItem]) -> Void = { _ in }
    /// Flat instance array from `{type:"ar"}`, 16 floats per body.
    var onARInstances: ([Float]) -> Void = { _ in }
    /// `{type:"coverage"}`: tile side (m), the raw tile array (7 numbers per tile) and the quality stats.
    var onCoverage: (_ tile: Float, _ tiles: CoverageTiles?, _ stats: ScanQuality?) -> Void = { _, _, _ in }

    private let schemeHandler: BonkSchemeHandler
    private var lastURL: URL?

    init(store: FrameStore) {
        self.store = store
        schemeHandler = BonkSchemeHandler(store: store)
        let config = WKWebViewConfiguration()
        config.setURLSchemeHandler(schemeHandler, forURLScheme: "bonk")
        config.allowsInlineMediaPlayback = true
        webView = WKWebView(frame: .zero, configuration: config)
        webView.isOpaque = false
        webView.backgroundColor = UIColor(red: 0x0e / 255, green: 0x0f / 255, blue: 0x13 / 255, alpha: 1)
        webView.scrollView.isScrollEnabled = false
        webView.scrollView.bounces = false
        webView.scrollView.contentInsetAdjustmentBehavior = .never
        #if DEBUG
        webView.isInspectable = true
        #endif
        super.init()
        schemeHandler.onCoverage = { [weak self] tile, tiles in self?.onCoverage(tile, tiles, nil) }
        webView.navigationDelegate = self
        config.userContentController.add(WeakMessageHandler(self), name: "bonk")
    }

    /// `nativeScan` loads the scan-fusion mode; otherwise the default desk scene.
    func load(nativeScan: Bool) {
        let url = URL(string: nativeScan ? "bonk://app/index.html?mode=native-scan" : "bonk://app/index.html")!
        lastURL = url
        webView.load(URLRequest(url: url))
    }

    func sendFrame(id: Int, metaJSON: String) {
        webView.evaluateJavaScript("window.bonkNative && window.bonkNative.frame(\(id), \(metaJSON))",
                                   completionHandler: nil)
    }

    /// `name`: the scan's file stem; the page saves the finished twin as `Captures/<name>.bonk`.
    func finish(name: String) { call("finish(\"\(name)\")") }

    func sendLabels(_ labels: [ObjectLabel]) {
        guard let data = try? JSONEncoder().encode(labels) else { return }
        call("labels(\(String(decoding: data, as: UTF8.self)))")
    }

    /// "pip" while the web view is the small live-preview card, "full" when it fills the screen.
    func setLayout(_ layout: String) { call("setLayout(\"\(layout)\")") }

    func arStart() { call("arStart()") }

    /// Rover drive input from the AR joystick, both in -1...1 (forward = up, turn > 0 = right).
    func arDrive(forward: Float, turn: Float) {
        func clean(_ x: Float) -> Float { x.isFinite ? min(1, max(-1, x)) : 0 }
        call("arDrive(\(clean(forward)), \(clean(turn)))")
    }
    func arStop() { call("arStop()") }

    func arThrow(origin: SIMD3<Float>, direction: SIMD3<Float>) {
        call("arThrow(\(Self.json(origin)), \(Self.json(direction)))")
    }

    /// Asks the web side to place a robot where the ray hits the scene; logs if unsupported.
    func arRobot(_ kind: String, origin: SIMD3<Float>, direction: SIMD3<Float>) {
        let js = """
            (window.bonkNative && typeof window.bonkNative.arRobot === 'function')
              ? (window.bonkNative.arRobot("\(kind)", \(Self.json(origin)), \(Self.json(direction))), true) : false
            """
        webView.evaluateJavaScript(js) { result, _ in
            if (result as? Bool) != true { print("Bonk Scan: window.bonkNative.arRobot is not available") }
        }
    }

    /// Calls `window.bonkNative.<expression>` if the web side defines that function.
    private func call(_ expression: String) {
        let name = expression.prefix { $0 != "(" }
        webView.evaluateJavaScript(
            "window.bonkNative && typeof window.bonkNative.\(name) === 'function' && window.bonkNative.\(expression)",
            completionHandler: nil)
    }

    private static func json(_ v: SIMD3<Float>) -> String {
        "[\(v.x.isFinite ? v.x : 0),\(v.y.isFinite ? v.y : 0),\(v.z.isFinite ? v.z : 0)]"
    }

    // MARK: JS -> Swift

    func userContentController(_ userContentController: WKUserContentController, didReceive message: WKScriptMessage) {
        guard let body = message.body as? [String: Any], let type = body["type"] as? String else { return }
        func int(_ key: String) -> Int? { (body[key] as? NSNumber)?.intValue }
        switch type {
        case "ready": onReady()
        case "stats": onStats(int("surfels") ?? 0, int("frames") ?? 0)
        case "frameDone": if let id = int("id") { store.remove(id) }
        case "error": onError(body["message"] as? String ?? "Unknown error")
        case "finished": onFinished()
        case "sharpen":
            switch body["state"] as? String {
            case "running":
                let p = (body["progress"] as? NSNumber)?.doubleValue ?? 0
                onSharpen("Sharpening to full detail… \(Int(p * 100))%")
            case "done":
                let s = (body["seconds"] as? NSNumber)?.intValue ?? 0
                onSharpen("Full detail ready (\(s) s)")
            default:
                onSharpen(body["message"] as? String)
            }
        case "classify":
            let items = (body["items"] as? [[String: Any]] ?? []).compactMap(ClassifyItem.init)
            onClassify(items)
        case "ar":
            // ~60 Hz, up to ~500 bodies x 16 numbers. NSNumber -> Float is the only conversion.
            guard let numbers = body["instances"] as? [NSNumber] else { return }
            onARInstances(numbers.map(\.floatValue))
        case "coverage":
            // Quality stats only; the tiles arrive as raw floats at bonk://app/__coverage.
            let tile = (body["tile"] as? NSNumber)?.floatValue ?? 0.03
            let stats = (body["stats"] as? [String: Any]).map(ScanQuality.init)
            onCoverage(tile, nil, stats)
        default: break
        }
    }

    // MARK: Navigation

    func webViewWebContentProcessDidTerminate(_ webView: WKWebView) {
        // Pending frames can never be acknowledged by the dead page.
        store.removeAll()
        onError("The playground crashed (likely out of memory) and was reloaded.")
        if let lastURL { webView.load(URLRequest(url: lastURL)) }
    }
}

/// `stats` of a `{type:"coverage"}` message: how good the scan is so far.
struct ScanQuality: Equatable, Sendable {
    var surfels = 0
    var areaM2 = 0.0
    /// Share of the scanned surface at good quality, 0–100.
    var goodPct = 0.0
    /// Typical surface detail (sample spacing) in millimetres.
    var detailMm = 0.0
    var frames = 0
    /// Overall scan quality, 0–1.
    var quality = 0.0
    /// What to do next, e.g. "Move closer for more detail".
    var hint = ""

    init() {}

    init(_ d: [String: Any]) {
        func num(_ key: String) -> Double {
            guard let v = (d[key] as? NSNumber)?.doubleValue, v.isFinite else { return 0 }
            return v
        }
        surfels = Int(num("surfels"))
        areaM2 = num("areaM2")
        goodPct = num("goodPct")
        detailMm = num("detailMm")
        frames = Int(num("frames"))
        quality = min(1, max(0, num("quality")))
        hint = (d["hint"] as? String) ?? ""
    }
}

/// Breaks the WKUserContentController -> handler retain cycle.
@MainActor
private final class WeakMessageHandler: NSObject, WKScriptMessageHandler {
    weak var target: (any WKScriptMessageHandler)?
    init(_ target: any WKScriptMessageHandler) { self.target = target }
    func userContentController(_ controller: WKUserContentController, didReceive message: WKScriptMessage) {
        target?.userContentController(controller, didReceive: message)
    }
}

/// Serves `bonk://app/...`:
/// - static files from the bundled `web/` folder,
/// - `__frame/<id>`: packed keyframe bytes,
/// - `__save?name=<file>` (POST): writes the body to Documents and opens a share sheet,
/// - `__capture?name=<stem>&o=<offset>&n=<bytes>`: a byte range of a saved raw capture.
@MainActor
final class BonkSchemeHandler: NSObject, WKURLSchemeHandler {
    private let store: FrameStore
    /// Coverage tiles POSTed by the page (main thread).
    var onCoverage: (Float, CoverageTiles) -> Void = { _, _ in }
    private let root = Bundle.main.resourceURL!.appendingPathComponent("web", isDirectory: true).standardizedFileURL

    static let mimeTypes = [
        "html": "text/html", "js": "text/javascript", "wasm": "application/wasm", "json": "application/json",
        "svg": "image/svg+xml", "jpg": "image/jpeg", "bonk": "application/octet-stream",
    ]

    init(store: FrameStore) { self.store = store }

    func webView(_ webView: WKWebView, start task: any WKURLSchemeTask) {
        guard let url = task.request.url, url.host == "app" else { return respond(task, status: 404) }
        let path = url.path

        if path.hasPrefix("/__frame/") {
            guard let id = Int(url.lastPathComponent), let bytes = store.bytes(for: id) else {
                return respond(task, status: 404)
            }
            return respond(task, data: bytes, mime: "application/octet-stream")
        }

        if path == "/__coverage" {
            guard task.request.httpMethod == "POST", let body = Self.body(of: task.request) else {
                return respond(task, status: 400)
            }
            let tile = URLComponents(url: url, resolvingAgainstBaseURL: false)?.queryItems?
                .first(where: { $0.name == "tile" })?.value.flatMap(Float.init) ?? 0.03
            respond(task, data: Data(), mime: "text/plain")
            onCoverage(tile, CoverageTiles(bytes: body))
            return
        }

        // A byte range of a saved raw capture, for the full-detail pass: the
        // page streams a scan frame by frame instead of holding ~300 MB.
        // 404 until the recorder has finished writing it.
        if path == "/__capture" {
            let query = URLComponents(url: url, resolvingAgainstBaseURL: false)?.queryItems ?? []
            func param(_ key: String) -> String? { query.first(where: { $0.name == key })?.value }
            guard let offset = param("o").flatMap(UInt64.init), let count = param("n").flatMap(Int.init),
                  count > 0, count <= 64 << 20 else { return respond(task, status: 400) }
            let file = CaptureRecorder.capturesDirectory
                .appendingPathComponent(Self.safeFileName(param("name")) + ".bonkcap")
            guard let handle = try? FileHandle(forReadingFrom: file) else { return respond(task, status: 404) }
            defer { try? handle.close() }
            do {
                try handle.seek(toOffset: offset)
                let data = try handle.read(upToCount: count) ?? Data()
                return respond(task, data: data, mime: "application/octet-stream", status: data.count == count ? 200 : 416)
            } catch {
                return respond(task, status: 416)
            }
        }

        if path == "/__semantic" {
            guard let data = store.semantic else { return respond(task, status: 404) }
            return respond(task, data: data, mime: "application/octet-stream")
        }

        if path == "/__save" {
            guard task.request.httpMethod == "POST", let body = Self.body(of: task.request) else {
                return respond(task, status: 400)
            }
            let query = URLComponents(url: url, resolvingAgainstBaseURL: false)?.queryItems ?? []
            func param(_ key: String) -> String? { query.first(where: { $0.name == key })?.value }
            let name = Self.safeFileName(param("name"))
            do {
                // dir=captures: next to the raw .bonkcap of the same scan (Documents/Captures).
                var dir = try FileManager.default.url(for: .documentDirectory, in: .userDomainMask,
                                                      appropriateFor: nil, create: true)
                if param("dir") == "captures" { dir = CaptureRecorder.capturesDirectory }
                try FileManager.default.createDirectory(at: dir, withIntermediateDirectories: true)
                let file = dir.appendingPathComponent(name)
                try body.write(to: file, options: .atomic)
                respond(task, data: Data(#"{"ok":true}"#.utf8), mime: "application/json")
                if param("share") != "0" { Self.share(file) }
            } catch {
                respond(task, status: 500)
            }
            return
        }

        let relative = path == "/" ? "index.html" : String(path.dropFirst())
        let file = root.appendingPathComponent(relative).standardizedFileURL
        guard file.path.hasPrefix(root.path + "/"), let data = try? Data(contentsOf: file) else {
            return respond(task, status: 404)
        }
        let mime = Self.mimeTypes[file.pathExtension.lowercased()] ?? "application/octet-stream"
        respond(task, data: data, mime: mime)
    }

    func webView(_ webView: WKWebView, stop task: any WKURLSchemeTask) {
        // Every response is completed synchronously in start(), so there is nothing to cancel.
    }

    private func respond(_ task: any WKURLSchemeTask, data: Data = Data(), mime: String = "text/plain", status: Int = 200) {
        let headers = ["Content-Type": mime, "Content-Length": String(data.count), "Cache-Control": "no-store"]
        let response = HTTPURLResponse(url: task.request.url ?? URL(string: "bonk://app/")!,
                                       statusCode: status, httpVersion: "HTTP/1.1", headerFields: headers)!
        task.didReceive(response)
        task.didReceive(data)
        task.didFinish()
    }

    /// WebKit may hand the POST body over as `httpBody` or, for larger bodies, as a stream.
    private static func body(of request: URLRequest) -> Data? {
        if let body = request.httpBody { return body }
        guard let stream = request.httpBodyStream else { return nil }
        stream.open()
        defer { stream.close() }
        var data = Data()
        let chunk = 1 << 16
        let buffer = UnsafeMutablePointer<UInt8>.allocate(capacity: chunk)
        defer { buffer.deallocate() }
        while true {
            let n = stream.read(buffer, maxLength: chunk)
            if n < 0 { return nil }
            if n == 0 { break }
            data.append(buffer, count: n)
        }
        return data
    }

    private static func safeFileName(_ name: String?) -> String {
        let base = (name ?? "").split(separator: "/").last.map(String.init) ?? ""
        let cleaned = base.filter { $0.isLetter || $0.isNumber || "-_. ".contains($0) }
            .trimmingCharacters(in: CharacterSet(charactersIn: ". "))
        return cleaned.isEmpty ? "scan.bonk" : cleaned
    }

    private static func share(_ file: URL) {
        let scenes = UIApplication.shared.connectedScenes.compactMap { $0 as? UIWindowScene }
        let scene = scenes.first { $0.activationState == .foregroundActive } ?? scenes.first
        guard var top = scene?.keyWindow?.rootViewController else { return }
        while let presented = top.presentedViewController { top = presented }
        let sheet = UIActivityViewController(activityItems: [file], applicationActivities: nil)
        if let popover = sheet.popoverPresentationController {
            popover.sourceView = top.view
            popover.sourceRect = CGRect(x: top.view.bounds.midX, y: top.view.bounds.midY, width: 0, height: 0)
            popover.permittedArrowDirections = []
        }
        top.present(sheet, animated: true)
    }
}
