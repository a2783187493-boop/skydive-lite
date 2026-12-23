// pure_input_helper — fixed CoreGraphics input layer for T1 pure-model evaluation.
// Line-oriented server on stdin/stdout. No retries, no fallbacks, no app-specific logic.
// Commands:
//   info
//   ping
//   click <x> <y> [hold_ms]
//   type <base64-utf8>
//   key <spec>          e.g. enter, tab, cmd+a, cmd+s, cmd+v, escape, pagedown
//   scroll <dy>         pixel wheel event (legacy convention: negative dy = scroll down)
//   move <x> <y>
//   quit
import Foundation
import CoreGraphics
import ApplicationServices
import Carbon

func nowEpochNs() -> UInt64 {
    var ts = timespec()
    clock_gettime(CLOCK_REALTIME, &ts)
    return UInt64(ts.tv_sec) * 1_000_000_000 + UInt64(ts.tv_nsec)
}

func emit(_ obj: [String: Any], exitCode: Int32? = nil) {
    let data = (try? JSONSerialization.data(withJSONObject: obj, options: [.sortedKeys])) ?? Data("{\"ok\":false}".utf8)
    FileHandle.standardOutput.write(data)
    FileHandle.standardOutput.write(Data([0x0a]))
    if let c = exitCode { exit(c) }
}

let kKeyCodes: [String: CGKeyCode] = [
    "a": 0, "s": 1, "d": 2, "f": 3, "h": 4, "g": 5, "z": 6, "x": 7, "c": 8, "v": 9, "b": 11,
    "q": 12, "w": 13, "e": 14, "r": 15, "y": 16, "t": 17, "1": 18, "2": 19, "3": 20, "4": 21,
    "6": 22, "5": 23, "=": 24, "9": 25, "7": 26, "-": 27, "8": 28, "0": 29, "]": 30, "o": 31,
    "u": 32, "[": 33, "i": 34, "p": 35, "return": 36, "enter": 36, "l": 37, "j": 38, "'": 39,
    "k": 40, ";": 41, "\\": 42, ",": 43, "/": 44, "n": 45, "m": 46, ".": 47, "tab": 48,
    "space": 49, " ": 49, "`": 50, "grave": 50, "delete": 51, "backspace": 51, "escape": 53,
    "esc": 53, "f1": 122, "f2": 120, "f3": 99, "f4": 118, "f5": 96, "f6": 97, "f7": 98,
    "f8": 100, "f9": 101, "f10": 109, "f11": 103, "f12": 111, "home": 115, "pageup": 116,
    "forwarddelete": 117, "end": 119, "pagedown": 121, "left": 123, "arrowleft": 123,
    "right": 124, "arrowright": 124, "down": 125, "arrowdown": 125, "up": 126, "arrowup": 126,
]

func displayBounds() -> CGRect { CGDisplayBounds(CGMainDisplayID()) }

func permsDict() -> [String: Any] {
    let b = displayBounds()
    let trusted = AXIsProcessTrusted()
    let postAccess: Bool
    if #available(macOS 10.15, *) {
        postAccess = CGPreflightPostEventAccess()
    } else {
        postAccess = true
    }
    return [
        "ok": true,
        "display": ["x": Double(b.origin.x), "y": Double(b.origin.y), "w": Double(b.size.width), "h": Double(b.size.height)],
        "ax_trusted": trusted,
        "post_event_access": postAccess,
    ]
}

final class PureInputServer {
    let src = CGEventSource(stateID: .hidSystemState)

    func postMouse(_ type: CGEventType, _ pt: CGPoint) -> [String: Any] {
        let t0 = nowEpochNs()
        if let ev = CGEvent(mouseEventSource: src, mouseType: type, mouseCursorPosition: pt, mouseButton: .left) {
            ev.flags = []
            if type != .mouseMoved {
                ev.setIntegerValueField(.mouseEventClickState, value: 1)
            }
            ev.post(tap: .cghidEventTap)
        }
        let t1 = nowEpochNs()
        return ["ok": true, "t_epoch_ns": NSNumber(value: t0), "t_post_epoch_ns": NSNumber(value: t1)]
    }

    func parseKeySpec(_ spec: String) -> (CGKeyCode, CGEventFlags)? {
        let parts = spec.lowercased().split(separator: "+").map(String.init)
        if parts.isEmpty { return nil }
        var flags: CGEventFlags = []
        for p in parts.dropLast() {
            switch p {
            case "cmd", "command": flags.insert(.maskCommand)
            case "shift": flags.insert(.maskShift)
            case "alt", "option", "opt": flags.insert(.maskAlternate)
            case "ctrl", "control": flags.insert(.maskControl)
            default: return nil
            }
        }
        let base = parts.last!
        guard let code = kKeyCodes[base] else { return nil }
        return (code, flags)
    }

    func postKey(_ code: CGKeyCode, flags: CGEventFlags, down: Bool) -> [String: Any] {
        let t0 = nowEpochNs()
        if let ev = CGEvent(keyboardEventSource: src, virtualKey: code, keyDown: down) {
            ev.flags = flags
            ev.post(tap: .cghidEventTap)
        }
        let t1 = nowEpochNs()
        return ["ok": true, "t_epoch_ns": NSNumber(value: t0), "t_post_epoch_ns": NSNumber(value: t1)]
    }

    func typeUnicode(_ text: String) -> [String: Any] {
        let units = Array(text.utf16)
        let t0 = nowEpochNs()
        var i = 0
        while i < units.count {
            let n = min(16, units.count - i)
            let chunk = Array(units[i..<(i + n)])
            if let dn = CGEvent(keyboardEventSource: src, virtualKey: 0, keyDown: true),
               let up = CGEvent(keyboardEventSource: src, virtualKey: 0, keyDown: false) {
                dn.flags = []
                up.flags = []
                chunk.withUnsafeBufferPointer { buf in
                    dn.keyboardSetUnicodeString(stringLength: n, unicodeString: buf.baseAddress!)
                    up.keyboardSetUnicodeString(stringLength: n, unicodeString: buf.baseAddress!)
                }
                dn.post(tap: .cghidEventTap)
                usleep(1200)
                up.post(tap: .cghidEventTap)
            }
            i += n
            usleep(4000)
        }
        let t1 = nowEpochNs()
        return ["ok": true, "t_epoch_ns": NSNumber(value: t0), "t_post_epoch_ns": NSNumber(value: t1), "utf16_len": units.count]
    }

    func handle(_ parts: [String]) -> [String: Any] {
        let cmd = (parts.first ?? "").lowercased()
        switch cmd {
        case "info":
            return permsDict()
        case "ping":
            return ["ok": true, "t_epoch_ns": NSNumber(value: nowEpochNs())]
        case "click":
            guard parts.count >= 3, let x = Double(parts[1]), let y = Double(parts[2]) else { return ["ok": false, "error": "bad args"] }
            let holdMs = parts.count >= 4 ? (Double(parts[3]) ?? 30.0) : 30.0
            let pt = CGPoint(x: x, y: y)
            _ = postMouse(.mouseMoved, pt)
            usleep(1500)
            let r1 = postMouse(.leftMouseDown, pt)
            if holdMs > 0 { usleep(UInt32(max(0, holdMs) * 1000.0)) }
            let r2 = postMouse(.leftMouseUp, pt)
            var r = r2
            r["ok"] = true
            r["cmd"] = "click"
            r["x"] = x
            r["y"] = y
            r["hold_ms"] = holdMs
            r["t_down_epoch_ns"] = r1["t_epoch_ns"]
            return r
        case "move":
            guard parts.count >= 3, let x = Double(parts[1]), let y = Double(parts[2]) else { return ["ok": false, "error": "bad args"] }
            var r = postMouse(.mouseMoved, CGPoint(x: x, y: y))
            r["cmd"] = "move"; r["x"] = x; r["y"] = y
            return r
        case "key":
            guard parts.count >= 2, let (code, flags) = parseKeySpec(parts[1]) else { return ["ok": false, "error": "bad key"] }
            let holdMs = parts.count >= 3 ? (Double(parts[2]) ?? 30.0) : 30.0
            let r1 = postKey(code, flags: flags, down: true)
            if holdMs > 0 { usleep(UInt32(max(0, holdMs) * 1000.0)) }
            let r2 = postKey(code, flags: flags, down: false)
            var r = r1
            r["ok"] = true; r["cmd"] = "key"; r["key"] = parts[1]; r["hold_ms"] = holdMs
            r["t_up_epoch_ns"] = r2["t_epoch_ns"]
            return r
        case "type":
            guard parts.count >= 2, let data = Data(base64Encoded: parts[1]), let text = String(data: data, encoding: .utf8) else {
                return ["ok": false, "error": "bad base64 text"]
            }
            var r = typeUnicode(text)
            r["cmd"] = "type"
            return r
        case "scroll":
            guard parts.count >= 2, let dy = Double(parts[1]) else { return ["ok": false, "error": "bad args"] }
            let t0 = nowEpochNs()
            if let ev = CGEvent(scrollWheelEvent2Source: src, units: .pixel, wheelCount: 1, wheel1: Int32(dy.rounded()), wheel2: 0, wheel3: 0) {
                ev.flags = []
                ev.post(tap: .cghidEventTap)
            }
            let t1 = nowEpochNs()
            return ["ok": true, "cmd": "scroll", "dy": dy, "t_epoch_ns": NSNumber(value: t0), "t_post_epoch_ns": NSNumber(value: t1)]
        case "quit", "exit":
            emit(["ok": true, "cmd": "quit"], exitCode: 0)
            exit(0)
        default:
            return ["ok": false, "error": "unknown command \(cmd)"]
        }
    }
}

let server = PureInputServer()
if CommandLine.arguments.count > 1 && CommandLine.arguments[1] == "info" {
    emit(permsDict(), exitCode: 0)
}
if CommandLine.arguments.count > 1 && CommandLine.arguments[1] == "serve" {
    emit(permsDict())
}
while let line = readLine() {
    let parts = line.split(separator: " ", maxSplits: 32, omittingEmptySubsequences: true).map(String.init)
    if parts.isEmpty { continue }
    emit(server.handle(parts))
}