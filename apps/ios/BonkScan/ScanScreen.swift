import ARKit
import RealityKit
import SwiftUI
import WebKit

/// Scan state shared by the AR session, the web bridge and the HUD.
@MainActor
@Observable
final class ScanModel {
    enum Phase { case scanning, finished }
    enum ViewMode: Hashable { case threeD, ar }

    var phase = Phase.scanning
    var viewMode = ViewMode.threeD
    var keyframes = 0
    var fusedFrames = 0
    var surfels = 0
    var tracking = "Starting…"
    var trackingOK = false
    var webReady = false
    var error: String?
    /// nil = not run yet; otherwise the number of objects Vision labelled.
    var identified: Int?
    var identifying = false

    @ObservationIgnored let store = FrameStore()
    @ObservationIgnored let images = KeyframeImages()
    @ObservationIgnored let bridge: WebBridge
    @ObservationIgnored let arView: ARView
    @ObservationIgnored private let playback: ARPlayback
    @ObservationIgnored private var capture: FrameCapture!
    @ObservationIgnored private var started = false
    /// Bumped on restart so late classification results from an old scan are dropped.
    @ObservationIgnored private var generation = 0
    @ObservationIgnored private var lastARApply: CFTimeInterval = 0
    /// AR instance messages are applied at most this often (latest wins).
    static let maxARHz: Double = 60

    init() {
        bridge = WebBridge(store: store)
        arView = ARView(frame: .zero, cameraMode: .ar, automaticallyConfigureSession: false)
        arView.renderOptions = [.disableMotionBlur, .disableDepthOfField, .disablePersonOcclusion, .disableCameraGrain]
        if ARWorldTrackingConfiguration.supportsSceneReconstruction(.mesh) {
            // Real surfaces hide virtual bodies behind them in "Play in AR".
            arView.environment.sceneUnderstanding.options.insert(.occlusion)
        }
        playback = ARPlayback(in: arView)
        capture = FrameCapture(
            store: store,
            images: images,
            onFrame: { [weak self] id, json in
                guard let self, self.phase == .scanning else { return }
                self.keyframes += 1
                self.bridge.sendFrame(id: id, metaJSON: json)
            },
            onTracking: { [weak self] text, ok in self?.tracking = text; self?.trackingOK = ok },
            onError: { [weak self] message in self?.error = message })
        arView.session.delegateQueue = capture.queue
        arView.session.delegate = capture

        bridge.onReady = { [weak self] in
            guard let self else { return }
            self.webReady = true
            self.store.setAccepting(self.phase == .scanning)
        }
        bridge.onStats = { [weak self] surfels, frames in self?.surfels = surfels; self?.fusedFrames = frames }
        bridge.onError = { [weak self] message in self?.error = message }
        bridge.onClassify = { [weak self] items in self?.classify(items) }
        bridge.onARInstances = { [weak self] instances in self?.applyAR(instances) }
    }

    func startIfNeeded() {
        guard !started else { return }
        started = true
        bridge.load(nativeScan: true)
        runSession(reset: true)
    }

    /// Stops taking keyframes and hands the scan to the web side. The AR session keeps
    /// running so the twin can be played in AR, in the same world frame.
    func finish() {
        store.setAccepting(false)
        phase = .finished
        viewMode = .threeD
        bridge.finish()
    }

    /// Discards everything (pending frames, images, web state, tracking) and scans again.
    func restart() {
        setViewMode(.threeD)
        generation += 1
        store.setAccepting(false)
        store.removeAll()
        images.removeAll()
        capture.reset()
        playback.clear()
        keyframes = 0; fusedFrames = 0; surfels = 0
        webReady = false; error = nil
        identified = nil; identifying = false
        phase = .scanning
        bridge.load(nativeScan: true)
        runSession(reset: true)
    }

    func setViewMode(_ mode: ViewMode) {
        guard mode != viewMode else { return }
        viewMode = mode
        playback.isActive = mode == .ar
        if mode == .ar {
            bridge.arStart()
        } else {
            bridge.arStop()
            playback.clear()
        }
    }

    /// Tap in AR: throw a ball along the camera ray through the tapped point.
    func arTap(at point: CGPoint) {
        guard phase == .finished, viewMode == .ar, let ray = arView.ray(through: point) else { return }
        bridge.arThrow(origin: ray.origin, direction: ray.direction)
    }

    /// Drops a rover where the ray through the screen centre hits the scene.
    func dropRobot() {
        let centre = CGPoint(x: arView.bounds.midX, y: arView.bounds.midY)
        guard viewMode == .ar, let ray = arView.ray(through: centre) else { return }
        bridge.arRobot("rover", origin: ray.origin, direction: ray.direction)
    }

    private func applyAR(_ instances: [Float]) {
        guard phase == .finished, viewMode == .ar else { return }
        let now = CACurrentMediaTime()
        guard now - lastARApply >= 1 / Self.maxARHz * 0.9 else { return }
        lastARApply = now
        playback.apply(instances)
    }

    private func classify(_ items: [ClassifyItem]) {
        guard !items.isEmpty else { identified = 0; return }
        identifying = true
        let generation = self.generation
        let images = self.images
        DispatchQueue.global(qos: .userInitiated).async {
            let labels = Classifier.classify(items, images: images)
            DispatchQueue.main.async {
                MainActor.assumeIsolated { [weak self] in
                    guard let self, self.generation == generation else { return }
                    self.identifying = false
                    self.identified = Set(labels.map(\.objectId)).count
                    if !labels.isEmpty { self.bridge.sendLabels(labels) }
                }
            }
        }
    }

    private func runSession(reset: Bool) {
        let config = ARWorldTrackingConfiguration()
        config.worldAlignment = .gravity
        var semantics: ARConfiguration.FrameSemantics = [.sceneDepth]
        if ARWorldTrackingConfiguration.supportsFrameSemantics(.smoothedSceneDepth) {
            semantics.insert(.smoothedSceneDepth)
        }
        config.frameSemantics = semantics
        if ARWorldTrackingConfiguration.supportsSceneReconstruction(.mesh) {
            config.sceneReconstruction = .mesh
        }
        arView.session.run(config, options: reset ? [.resetTracking, .removeExistingAnchors] : [])
        UIApplication.shared.isIdleTimerDisabled = true
    }
}

struct ScanScreen: View {
    @State private var model = ScanModel()

    private var showsCamera: Bool { model.phase == .scanning || model.viewMode == .ar }

    var body: some View {
        ZStack {
            // The web view always exists and stays in the hierarchy (not hidden), so it keeps
            // fusing frames while scanning and keeps running physics in AR. The AR view covers it.
            PlaygroundView(bridge: model.bridge)
            if showsCamera {
                ARViewContainer(arView: model.arView)
                    .ignoresSafeArea()
                    .onTapGesture(coordinateSpace: .local) { model.arTap(at: $0) }
            }
            if model.phase == .scanning {
                scanHUD
            } else {
                playHUD
            }
        }
        .statusBarHidden(showsCamera)
        .onAppear { model.startIfNeeded() }
    }

    private var scanHUD: some View {
        VStack(spacing: 10) {
            VStack(spacing: 4) {
                HStack(spacing: 6) {
                    Circle().fill(model.trackingOK ? Color.green : Color.orange).frame(width: 8, height: 8)
                    Text(model.tracking)
                }
                .font(.subheadline.weight(.semibold))
                Text("Keyframes \(model.keyframes) · Fused \(model.fusedFrames) · Surfels \(model.surfels.formatted())")
                    .font(.caption.monospacedDigit())
                if !model.webReady {
                    Text("Loading playground…").font(.caption).foregroundStyle(.secondary)
                }
                if let error = model.error {
                    Text(error).font(.caption).foregroundStyle(.red).multilineTextAlignment(.center)
                }
            }
            .padding(.horizontal, 14)
            .padding(.vertical, 8)
            .background(.ultraThinMaterial, in: RoundedRectangle(cornerRadius: 14))

            Spacer()

            HStack(spacing: 16) {
                Button("Cancel", role: .cancel) { model.restart() }
                    .buttonStyle(.bordered)
                    .tint(.white)
                Button("Finish") { model.finish() }
                    .buttonStyle(.borderedProminent)
                    .tint(Color.bonkAccent)
                    .foregroundStyle(.black)
                    .disabled(model.keyframes == 0)
            }
            .controlSize(.large)
        }
        .padding()
    }

    /// After Finish: bottom-left so it stays clear of the playground's own panels.
    private var playHUD: some View {
        VStack(alignment: .leading, spacing: 8) {
            Spacer()
            let lines = statusLines
            if !lines.isEmpty {
                VStack(alignment: .leading, spacing: 2) {
                    ForEach(lines, id: \.self) { Text($0) }
                }
                .font(.caption)
                .padding(.horizontal, 10)
                .padding(.vertical, 6)
                .background(.ultraThinMaterial, in: RoundedRectangle(cornerRadius: 10))
            }
            HStack(spacing: 8) {
                Button("New scan", systemImage: "arrow.counterclockwise") { model.restart() }
                    .labelStyle(.iconOnly)
                    .buttonStyle(.bordered)
                    .tint(.white)
                Picker("View", selection: Binding(get: { model.viewMode }, set: { model.setViewMode($0) })) {
                    Text("3D").tag(ScanModel.ViewMode.threeD)
                    Text("AR").tag(ScanModel.ViewMode.ar)
                }
                .pickerStyle(.segmented)
                .frame(width: 110)
                if model.viewMode == .ar {
                    Button("Drop robot") { model.dropRobot() }
                        .buttonStyle(.borderedProminent)
                        .tint(Color.bonkAccent)
                        .foregroundStyle(.black)
                }
            }
            .controlSize(.regular)
        }
        .frame(maxWidth: .infinity, alignment: .leading)
        .padding(12)
    }

    private var statusLines: [String] {
        var lines: [String] = []
        if model.identifying {
            lines.append("Identifying objects…")
        } else if let n = model.identified {
            lines.append("Identified \(n) object\(n == 1 ? "" : "s")")
        }
        if model.viewMode == .ar { lines.append("Tap to throw a ball") }
        if let error = model.error { lines.append(error) }
        return lines
    }
}

/// The playground web view, inside the safe area so its panels clear the notch.
struct PlaygroundView: View {
    let bridge: WebBridge

    var body: some View {
        ZStack {
            Color.bonkBackground.ignoresSafeArea()
            WebViewContainer(webView: bridge.webView)
        }
    }
}

struct WebViewContainer: UIViewRepresentable {
    let webView: WKWebView
    func makeUIView(context: Context) -> WKWebView { webView }
    func updateUIView(_ uiView: WKWebView, context: Context) {}
}

struct ARViewContainer: UIViewRepresentable {
    let arView: ARView
    func makeUIView(context: Context) -> ARView { arView }
    func updateUIView(_ uiView: ARView, context: Context) {}
}
