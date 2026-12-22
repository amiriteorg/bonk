import AVFoundation
import SwiftUI
import VisionKit

struct PairScreen: View {
    @Environment(Teleop.self) private var teleop
    @Environment(\.openURL) private var openURL
    @State private var access = AVCaptureDevice.authorizationStatus(for: .video)

    var body: some View {
        VStack(alignment: .leading, spacing: 0) {
            Text("Scan the code on your computer")
                .font(.largeTitle.bold())
                .fixedSize(horizontal: false, vertical: true)
            Text("Run `bonk-teleop sim` there. Phone and computer need the same Wi-Fi.")
                .foregroundStyle(.secondary)
                .padding(.top, 8)

            Group {
                if access == .denied || access == .restricted {
                    VStack(spacing: 16) {
                        Text("Bonk Teleop needs the camera to scan the code and to track the phone.")
                            .multilineTextAlignment(.center)
                        Button("Open Settings") { openURL(URL(string: UIApplication.openSettingsURLString)!) }
                            .buttonStyle(BonkButton(primary: true))
                    }
                    .padding(24)
                    .frame(maxWidth: .infinity, maxHeight: .infinity)
                } else if access == .authorized && DataScannerViewController.isSupported {
                    CodeScanner { teleop.open($0) }
                } else {
                    Color.clear
                }
            }
            .background(Color.bonkPanel)
            .clipShape(.rect(cornerRadius: 20))
            .padding(.vertical, 24)

            if let problem = teleop.problem {
                Text(problem).foregroundStyle(Color.bonkWarn).padding(.bottom, 16)
            }
            PasteButton(payloadType: String.self) { items in
                Task { @MainActor in if let text = items.first { teleop.open(text) } }
            }
            .tint(Color.bonkPanel)
            .frame(maxWidth: .infinity)
        }
        .padding(24)
        .frame(maxWidth: .infinity, maxHeight: .infinity, alignment: .topLeading)
        .background(Color.bonkBackground)
        .task {
            if access == .notDetermined {
                _ = await AVCaptureDevice.requestAccess(for: .video)
                access = AVCaptureDevice.authorizationStatus(for: .video)
            }
        }
    }
}

private struct CodeScanner: UIViewControllerRepresentable {
    let found: (String) -> Void

    func makeUIViewController(context: Context) -> DataScannerViewController {
        let scanner = DataScannerViewController(recognizedDataTypes: [.barcode(symbologies: [.qr])])
        scanner.delegate = context.coordinator
        try? scanner.startScanning()
        return scanner
    }

    func updateUIViewController(_ scanner: DataScannerViewController, context: Context) {}

    static func dismantleUIViewController(_ scanner: DataScannerViewController, coordinator: Coordinator) {
        scanner.stopScanning()  // ARKit needs the camera next
    }

    func makeCoordinator() -> Coordinator { Coordinator(found: found) }

    final class Coordinator: NSObject, DataScannerViewControllerDelegate {
        let found: (String) -> Void
        init(found: @escaping (String) -> Void) { self.found = found }

        func dataScanner(_ scanner: DataScannerViewController, didAdd items: [RecognizedItem], allItems: [RecognizedItem]) {
            for case .barcode(let code) in items {
                if let text = code.payloadStringValue { return found(text) }
            }
        }
    }
}

struct BonkButton: ButtonStyle {
    var primary = false

    func makeBody(configuration: Configuration) -> some View {
        configuration.label
            .font(.body.weight(.semibold))
            .lineLimit(1)
            .frame(maxWidth: .infinity, minHeight: 48)
            .padding(.horizontal, 12)
            .foregroundStyle(primary ? Color.bonkInk : .primary)
            .background(primary ? Color.bonkAccent : Color.bonkPanel, in: .rect(cornerRadius: 14))
            .opacity(configuration.isPressed ? 0.7 : 1)
    }
}
