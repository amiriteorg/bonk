import AVFoundation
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
    /// The raw capture written on Finish (Documents/Captures, visible in the Files app).
    var savedCapture: String?
    var sharpenStatus: String?
    /// File stem of the current scan's .bonkcap and .bonk.
    @ObservationIgnored private var scanName = CaptureRecorder.newScanName()
    /// The phone's temperature, when it matters ("Phone is warm — …").
    var heat: String?
    /// Latest `stats` of a `{type:"coverage"}` message; nil until the web side sends one.
    var quality: ScanQuality?
    /// The coverage overlay in the camera view (scanning only).
    var showCoverage = true { didSet { updateCoverageVisibility() } }
    /// While scanning the web view is a picture-in-picture card; tapping it toggles a larger card.
    var pipExpanded = false

    @ObservationIgnored let store = FrameStore()
    @ObservationIgnored let images = KeyframeImages()
    @ObservationIgnored let bridge: WebBridge
    @ObservationIgnored let arView: ARView
    @ObservationIgnored private let playback: ARPlayback
    @ObservationIgnored private let coverage: CoverageOverlay
    @ObservationIgnored private var capture: FrameCapture!
    @ObservationIgnored private var started = false
    /// Bumped on restart so late classification results from an old scan are dropped.
    @ObservationIgnored private var generation = 0
    @ObservationIgnored private var lastARApply: CFTimeInterval = 0
    /// Joystick input (forward, turn), sent at `driveHz` while the stick is held.
    @ObservationIgnored private var driveInput = SIMD2<Float>.zero
    @ObservationIgnored private var driveTask: Task<Void, Never>?
    @ObservationIgnored private let throwHaptic: UIImpactFeedbackGenerator
    /// AR instance messages are applied at most this often (latest wins).
    static let maxARHz: Double = 60
    static let driveHz: Double = 20

    init() {
        bridge = WebBridge(store: store)
        arView = ARView(frame: .zero, cameraMode: .ar, automaticallyConfigureSession: false)
        // People occlusion and AR environment lighting stay enabled (not in this list): they take
        // effect when the session runs person segmentation / environment texturing.
        arView.renderOptions = [.disableMotionBlur, .disableDepthOfField, .disableCameraGrain]
        playback = ARPlayback(in: arView)
        coverage = CoverageOverlay(in: arView)
        throwHaptic = UIImpactFeedbackGenerator(style: .light)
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
            // The page starts full screen; while scanning it is the live-preview card.
            if self.phase == .scanning { self.bridge.setLayout("pip") }
        }
        bridge.onStats = { [weak self] surfels, frames in self?.surfels = surfels; self?.fusedFrames = frames }
        bridge.onError = { [weak self] message in self?.error = message }
        bridge.onSharpen = { [weak self] status in self?.sharpenStatus = status }
        bridge.onClassify = { [weak self] items in self?.classify(items) }
        bridge.onARInstances = { [weak self] instances in self?.applyAR(instances) }
        bridge.onCoverage = { [weak self] tile, tiles, stats in
            guard let self, self.phase == .scanning else { return }
            if let stats {
                self.quality = stats
                self.surfels = stats.surfels
                self.fusedFrames = stats.frames
            }
            if let tiles { self.coverage.update(tile: tile, tiles: tiles) }
        }
        updateCoverageVisibility()
        NotificationCenter.default.addObserver(
            forName: ProcessInfo.thermalStateDidChangeNotification, object: nil, queue: .main
        ) { [weak self] _ in
            MainActor.assumeIsolated { self?.thermalChanged() }
        }
        thermalChanged()
    }

    /// Hot phone: fewer keyframes (FrameCapture), no coverage overlay, and a word to the user.
    private func thermalChanged() {
        switch ProcessInfo.processInfo.thermalState {
        case .serious:
            heat = "Phone is warm — scanning slower to cool down"
        case .critical:
            heat = "Phone is hot — finish soon; the raw scan is kept"
        default:
            heat = nil
        }
        updateCoverageVisibility()
    }

    func startIfNeeded() {
        guard !started else { return }
        started = true
        bridge.load(nativeScan: true)
        runSession(reset: true)
        scanName = CaptureRecorder.newScanName()
        capture.startRecording()
    }

    /// "iPhone19,7 LiDAR (Bonk Scan)": the hardware model, for comparing captures across devices.
    private static var deviceName: String {
        var info = utsname()
        uname(&info)
        let model = withUnsafeBytes(of: &info.machine) { raw in
            String(decoding: raw.prefix { $0 != 0 }, as: UTF8.self)
        }
        return "\(model) LiDAR (Bonk Scan)"
    }

    /// Stops taking keyframes and hands the scan to the web side. The AR session keeps
    /// running (reconfigured for play, tracking kept) so the twin can be played in AR, in the
    /// same world frame.
    func finish() {
        store.setAccepting(false)
        phase = .finished
        viewMode = .threeD
        pipExpanded = false
        updateCoverageVisibility()
        bridge.setLayout("full")
        // ARKit's scene labels, for the page's segmentation and saved next to the raw scan.
        let points = MeshSemantics.points(from: arView.session.currentFrame?.anchors ?? [])
        let semantic = points.isEmpty ? nil : MeshSemantics.encode(points)
        store.setSemantic(semantic)
        if let semantic {
            let url = CaptureRecorder.capturesDirectory.appendingPathComponent("\(scanName).semantic")
            Task.detached {
                try? FileManager.default.createDirectory(at: CaptureRecorder.capturesDirectory,
                                                         withIntermediateDirectories: true)
                try? semantic.write(to: url, options: .atomic)
            }
        }
        bridge.finish(name: scanName)
        runSession(reset: false)
        capture.finishRecording(device: Self.deviceName, name: scanName) { [weak self] url, frames, bytes, photos in
            guard let self, let url else { return }
            let mb = Double(bytes) / 1_048_576
            self.savedCapture = "Raw scan saved: \(frames) frames, \(String(format: "%.0f", mb)) MB, \(photos) photos — Files › Bonk Scan › Captures › \(url.lastPathComponent)"
        }
    }

    /// Discards everything (pending frames, images, web state, tracking) and scans again.
    func restart() {
        setViewMode(.threeD)
        stopDriving()
        generation += 1
        store.setAccepting(false)
        store.removeAll()
        images.removeAll()
        capture.reset()
        playback.clear()
        coverage.clear()
        keyframes = 0; fusedFrames = 0; surfels = 0
        webReady = false; error = nil
        identified = nil; identifying = false
        savedCapture = nil
        sharpenStatus = nil
        quality = nil
        pipExpanded = false
        phase = .scanning
        showCoverage = true
        updateCoverageVisibility()
        bridge.load(nativeScan: true)
        runSession(reset: true)
        scanName = CaptureRecorder.newScanName()
        capture.startRecording()
    }

    func setViewMode(_ mode: ViewMode) {
        guard mode != viewMode else { return }
        viewMode = mode
        playback.isActive = mode == .ar
        if mode == .ar {
            throwHaptic.prepare()
            bridge.arStart()
        } else {
            stopDriving()
            bridge.arStop()
            playback.clear()
        }
    }

    /// Tap in AR: throw a ball along the camera ray through the tapped point.
    func arTap(at point: CGPoint) {
        guard phase == .finished, viewMode == .ar, let ray = arView.ray(through: point) else { return }
        bridge.arThrow(origin: ray.origin, direction: ray.direction)
        throwHaptic.impactOccurred()
        throwHaptic.prepare()
    }

    /// Drops a rover where the ray through the screen centre hits the scene.
    func dropRobot() {
        let centre = CGPoint(x: arView.bounds.midX, y: arView.bounds.midY)
        guard viewMode == .ar, let ray = arView.ray(through: centre) else { return }
        bridge.arRobot("rover", origin: ray.origin, direction: ray.direction)
    }

    /// Joystick: (forward, turn) in -1...1 while held, nil on release. While held, the latest
    /// input is sent to `arDrive` at `driveHz`; release sends `arDrive(0, 0)`.
    func drive(_ input: SIMD2<Float>?) {
        guard let input, phase == .finished, viewMode == .ar else { return stopDriving() }
        driveInput = input
        guard driveTask == nil else { return }
        driveTask = Task { [weak self] in
            while !Task.isCancelled {
                guard let self else { return }
                self.bridge.arDrive(forward: self.driveInput.x, turn: self.driveInput.y)
                try? await Task.sleep(for: .seconds(1 / Self.driveHz))
            }
        }
    }

    private func stopDriving() {
        guard let task = driveTask else { return }
        task.cancel()
        driveTask = nil
        driveInput = .zero
        bridge.arDrive(forward: 0, turn: 0)
    }

    private func updateCoverageVisibility() {
        let hot = ProcessInfo.processInfo.thermalState.rawValue >= ProcessInfo.ThermalState.serious.rawValue
        coverage.isVisible = showCoverage && phase == .scanning && !hot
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

    /// Runs the session for the current phase. `reset: false` keeps tracking, the world frame and
    /// the scene-reconstruction anchors (used when switching from scanning to play).
    private func runSession(reset: Bool) {
        let config = ARWorldTrackingConfiguration()
        config.worldAlignment = .gravity
        // Environment probes light and reflect the AR bodies with the real room: only needed to
        // play. While scanning they are GPU work the scan doesn't use (and heat).
        config.environmentTexturing = phase == .finished ? .automatic : .none
        config.frameSemantics = Self.frameSemantics(for: phase)
        let mesh = ARWorldTrackingConfiguration.supportsSceneReconstruction(.mesh)
        // With classification where available: wall / floor / table / door… labels feed
        // segmentation (MeshSemantics).
        if ARWorldTrackingConfiguration.supportsSceneReconstruction(.meshWithClassification) {
            config.sceneReconstruction = .meshWithClassification
        } else if mesh {
            config.sceneReconstruction = .mesh
        }
        arView.session.run(config, options: reset ? [.resetTracking, .removeExistingAnchors] : [])
        Self.setExposureBias(phase == .scanning ? Self.scanExposureBias : 0)
        // Real surfaces hide virtual bodies behind them in "Play in AR". Not while scanning: the
        // coverage tiles sit 2 mm above the surfaces and the coarse reconstruction mesh would hide them.
        if mesh && phase == .finished {
            arView.environment.sceneUnderstanding.options.insert(.occlusion)
        } else {
            arView.environment.sceneUnderstanding.options.remove(.occlusion)
        }
        UIApplication.shared.isIdleTimerDisabled = true
    }

    /// Real indoor scans came out ~2 EV under (median exposure offset −2.3 EV with the shutter
    /// pinned at 1/60 s): dark colour, and dark frames had 5–10× more low-confidence depth.
    /// While scanning, ask the camera for one stop more (it raises gain; the shutter stays).
    static let scanExposureBias: Float = 1.0

    static func setExposureBias(_ ev: Float) {
        guard let device = ARWorldTrackingConfiguration.configurableCaptureDeviceForPrimaryCamera else { return }
        do {
            try device.lockForConfiguration()
            let bias = min(max(ev, device.minExposureTargetBias), device.maxExposureTargetBias)
            device.setExposureTargetBias(bias, completionHandler: nil)
            device.unlockForConfiguration()
        } catch {
            print("Bonk Scan: exposure bias not set: \(error)")
        }
    }

    /// Scanning needs scene depth for the keyframes and nothing else. Play needs people segmentation
    /// (hands and people hide the bodies behind them) and no longer needs scene depth, so the two are
    /// never requested together: the scan pipeline stays exactly as before, and no combination has
    /// to be supported by the device.
    static func frameSemantics(for phase: Phase) -> ARConfiguration.FrameSemantics {
        switch phase {
        case .scanning:
            // One depth stream: the smoothed one where available (it is what FrameCapture
            // keyframes). Person segmentation is off while scanning: it ran the Neural Engine
            // every frame, and on real scans it masked more clothes and bags than people.
            return ARWorldTrackingConfiguration.supportsFrameSemantics(.smoothedSceneDepth)
                ? [.smoothedSceneDepth] : [.sceneDepth]
        case .finished:
            return ARWorldTrackingConfiguration.supportsFrameSemantics(.personSegmentationWithDepth)
                ? [.personSegmentationWithDepth] : []
        }
    }
}

struct ScanScreen: View {
    @State private var model = ScanModel()

    private var showsCamera: Bool { model.phase == .scanning || model.viewMode == .ar }
    /// While scanning the web view is a live 3D preview card over the camera.
    private var webIsPiP: Bool { model.phase == .scanning }

    var body: some View {
        GeometryReader { geo in
            ZStack {
                Color.bonkBackground.ignoresSafeArea()
                if showsCamera {
                    ARViewContainer(arView: model.arView)
                        .ignoresSafeArea()
                        .onTapGesture(coordinateSpace: .local) { model.arTap(at: $0) }
                        .zIndex(1)
                }
                // The web view always exists at this one place in the hierarchy and is never hidden,
                // so it keeps fusing frames while scanning and keeps running physics in AR. Only its
                // frame and z-order change: PiP card above the camera while scanning, full screen
                // after Finish, covered by the camera in AR.
                webCard(in: geo.size)
                    .zIndex(webIsPiP ? 2 : 0)
                Group {
                    if model.phase == .scanning { scanHUD } else { playHUD }
                }
                .zIndex(3)
            }
        }
        .statusBarHidden(showsCamera)
        .onAppear { model.startIfNeeded() }
    }

    // MARK: Web view (PiP / full screen)

    private func webCard(in size: CGSize) -> some View {
        let pip = webIsPiP
        let margin: CGFloat = 12
        /// Space kept clear for the Cancel / Coverage / Finish row.
        let bottomReserve: CGFloat = 80
        var w = pip ? size.width * (model.pipExpanded ? 0.7 : 0.4) : size.width
        var h = pip ? w * 3 / 4 : size.height
        if pip, h > size.height * 0.55 {   // landscape
            h = size.height * 0.55
            w = h * 4 / 3
        }
        let radius: CGFloat = pip ? 16 : 0
        let shape = RoundedRectangle(cornerRadius: radius, style: .continuous)
        return WebViewContainer(webView: model.bridge.webView, cornerRadius: radius)
            .frame(width: max(w, 1), height: max(h, 1))
            .background {
                shape.fill(Color.bonkBackground)
                    .shadow(color: .black.opacity(pip ? 0.5 : 0), radius: 14, y: 6)
            }
            .overlay {
                if pip {
                    pipChrome
                    shape.strokeBorder(.white.opacity(0.25), lineWidth: 1)
                }
            }
            .position(x: pip ? size.width - margin - w / 2 : size.width / 2,
                      y: pip ? size.height - bottomReserve - h / 2 : size.height / 2)
            .animation(.spring(duration: 0.35), value: model.pipExpanded)
            .animation(.spring(duration: 0.35), value: pip)
    }

    /// Covers the PiP card: a tap toggles its size (the card is a preview, not interactive).
    private var pipChrome: some View {
        ZStack(alignment: .topLeading) {
            Color.clear
                .contentShape(Rectangle())
                .onTapGesture { model.pipExpanded.toggle() }
            HStack {
                Label("Live 3D", systemImage: "cube.transparent")
                    .font(.caption2.weight(.semibold))
                    .padding(.horizontal, 7)
                    .padding(.vertical, 3)
                    .background(.ultraThinMaterial, in: Capsule())
                Spacer()
                Image(systemName: model.pipExpanded
                      ? "arrow.down.right.and.arrow.up.left" : "arrow.up.left.and.arrow.down.right")
                    .font(.caption2.weight(.bold))
                    .padding(5)
                    .background(.ultraThinMaterial, in: Circle())
            }
            .padding(7)
            .allowsHitTesting(false)
        }
    }

    // MARK: Scanning HUD

    private var scanHUD: some View {
        VStack(spacing: 10) {
            qualityCard
            Spacer()
            HStack(spacing: 10) {
                Button("Cancel", role: .cancel) { model.restart() }
                    .buttonStyle(.bordered)
                    .tint(.white)
                Toggle(isOn: $model.showCoverage) {
                    Label("Coverage", systemImage: "square.grid.3x3.square")
                }
                .toggleStyle(.button)
                .buttonStyle(.bordered)
                .tint(model.showCoverage ? Color.bonkAccent : .white)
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

    private var qualityCard: some View {
        let q = model.quality
        let hint = hintText
        return HStack(spacing: 12) {
            QualityRing(quality: q?.quality, goodPct: q?.goodPct)
            VStack(alignment: .leading, spacing: 3) {
                // Overlapping in a ZStack so the old and new hint cross-fade without a layout jump.
                ZStack(alignment: .leading) {
                    Text(hint)
                        .font(.headline)
                        .lineLimit(2)
                        .minimumScaleFactor(0.85)
                        .id(hint)
                        .transition(.push(from: .bottom))
                }
                .frame(maxWidth: .infinity, alignment: .leading)
                .clipped()
                Text(metricsText)
                    .font(.caption.monospacedDigit())
                    .foregroundStyle(.white.opacity(0.85))
                    .contentTransition(.numericText())
                HStack(spacing: 5) {
                    Circle().fill(model.trackingOK ? Color.green : Color.orange).frame(width: 6, height: 6)
                    Text(model.tracking)
                }
                .font(.caption2)
                .foregroundStyle(.secondary)
                if let heat = model.heat {
                    Label(heat, systemImage: "thermometer.high")
                        .font(.caption2)
                        .foregroundStyle(.orange)
                }
                if let error = model.error {
                    Text(error).font(.caption2).foregroundStyle(.red).lineLimit(3)
                }
            }
        }
        .padding(.horizontal, 12)
        .padding(.vertical, 10)
        .frame(maxWidth: 520)
        .background(.ultraThinMaterial, in: RoundedRectangle(cornerRadius: 20, style: .continuous))
        .animation(.snappy(duration: 0.35), value: hint)
        .animation(.default, value: metricsText)
    }

    private var hintText: String {
        if !model.webReady { return "Loading playground…" }
        if !model.trackingOK { return model.tracking }
        if let hint = model.quality?.hint, !hint.isEmpty { return hint }
        if model.keyframes == 0 { return "Point at a surface and move slowly" }
        return "Sweep slowly over everything you want"
    }

    private var metricsText: String {
        guard let q = model.quality else {
            return "Keyframes \(model.keyframes) · Fused \(model.fusedFrames) · \(Self.abbreviated(model.surfels)) surfels"
        }
        var parts: [String] = []
        if q.detailMm > 0 { parts.append("Detail ≈ \(Int(q.detailMm.rounded())) mm") }
        parts.append(String(format: "%.1f m²", q.areaM2))
        parts.append("\(Self.abbreviated(q.surfels)) surfels")
        parts.append("\(q.frames) frames")
        return parts.joined(separator: " · ")
    }

    /// 950 -> "950", 8_240 -> "8.2k", 182_400 -> "182k", 1_250_000 -> "1.3M".
    static func abbreviated(_ n: Int) -> String {
        switch n {
        case ..<1_000: return "\(n)"
        case ..<10_000: return String(format: "%.1fk", Double(n) / 1_000)
        case ..<1_000_000: return "\(Int((Double(n) / 1_000).rounded()))k"
        default: return String(format: "%.1fM", Double(n) / 1_000_000)
        }
    }

    // MARK: Play HUD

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
            if model.viewMode == .ar {
                DriveJoystick { model.drive($0) }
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
        if let saved = model.savedCapture { lines.append(saved) }
        if let sharpen = model.sharpenStatus { lines.append(sharpen) }
        if model.viewMode == .ar { lines.append("Tap to throw a ball") }
        if let error = model.error { lines.append(error) }
        return lines
    }
}

/// Coverage quality colours, shared by the AR overlay buckets and the HUD ring.
extension Color {
    static let coveragePoor = Color(uiColor: CoverageOverlay.colours[0])
    static let coverageFair = Color(uiColor: CoverageOverlay.colours[1])
    static let coverageGood = Color(uiColor: CoverageOverlay.colours[2])
}

/// Overall scan quality (0–1) as a ring, with the share of good surface in the middle.
struct QualityRing: View {
    let quality: Double?
    let goodPct: Double?

    var body: some View {
        let q = quality ?? 0
        ZStack {
            Circle().stroke(.white.opacity(0.18), lineWidth: 6)
            Circle()
                .trim(from: 0, to: q)
                .stroke(colour(q), style: StrokeStyle(lineWidth: 6, lineCap: .round))
                .rotationEffect(.degrees(-90))
            VStack(spacing: -1) {
                Text(goodPct.map { "\(Int($0.rounded()))%" } ?? "–")
                    .font(.system(size: 15, weight: .bold, design: .rounded).monospacedDigit())
                    .contentTransition(.numericText())
                Text("good")
                    .font(.system(size: 9, weight: .medium))
                    .foregroundStyle(.secondary)
            }
        }
        .frame(width: 54, height: 54)
        .animation(.easeOut(duration: 0.6), value: q)
        .animation(.default, value: goodPct)
        .accessibilityElement(children: .ignore)
        .accessibilityLabel("Scan quality")
        .accessibilityValue(goodPct.map { "\(Int($0.rounded())) percent good" } ?? "Not measured yet")
    }

    private func colour(_ q: Double) -> Color {
        q < Double(CoverageOverlay.bucketBounds.0) ? .coveragePoor
            : q < Double(CoverageOverlay.bucketBounds.1) ? .coverageFair : .coverageGood
    }
}

/// Thumb joystick for driving a rover in AR. Reports (forward, turn) in -1...1 while touched
/// (up = forward, right = turn right) and nil on release.
struct DriveJoystick: View {
    let onChange: (SIMD2<Float>?) -> Void
    @State private var knob = CGSize.zero
    private let travel: CGFloat = 44
    private let side: CGFloat = 124

    var body: some View {
        VStack(spacing: 4) {
            ZStack {
                Circle()
                    .fill(.ultraThinMaterial)
                    .overlay(Circle().strokeBorder(.white.opacity(0.3), lineWidth: 1))
                Image(systemName: "arrowtriangle.up.fill")
                    .font(.system(size: 9))
                    .foregroundStyle(.white.opacity(0.5))
                    .offset(y: -side / 2 + 12)
                Circle()
                    .fill(Color.bonkAccent)
                    .frame(width: 52, height: 52)
                    .shadow(color: .black.opacity(0.35), radius: 4, y: 2)
                    .offset(knob)
            }
            .frame(width: side, height: side)
            .contentShape(Circle())
            .gesture(
                DragGesture(minimumDistance: 0, coordinateSpace: .local)
                    .onChanged { g in
                        var d = CGSize(width: g.location.x - side / 2, height: g.location.y - side / 2)
                        let length = hypot(d.width, d.height)
                        if length > travel { d = CGSize(width: d.width * travel / length, height: d.height * travel / length) }
                        knob = d
                        onChange(SIMD2(Float(-d.height / travel), Float(d.width / travel)))
                    }
                    .onEnded { _ in
                        withAnimation(.spring(duration: 0.25)) { knob = .zero }
                        onChange(nil)
                    })
            Text("Drive")
                .font(.caption.weight(.semibold))
                .padding(.horizontal, 8)
                .padding(.vertical, 2)
                .background(.ultraThinMaterial, in: Capsule())
        }
        .accessibilityElement(children: .ignore)
        .accessibilityLabel("Drive joystick")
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
    var cornerRadius: CGFloat = 0
    func makeUIView(context: Context) -> WKWebView { webView }
    func updateUIView(_ uiView: WKWebView, context: Context) {
        uiView.layer.cornerRadius = cornerRadius
        uiView.layer.cornerCurve = .continuous
        uiView.layer.masksToBounds = cornerRadius > 0
    }
}

struct ARViewContainer: UIViewRepresentable {
    let arView: ARView
    func makeUIView(context: Context) -> ARView { arView }
    func updateUIView(_ uiView: ARView, context: Context) {}
}
