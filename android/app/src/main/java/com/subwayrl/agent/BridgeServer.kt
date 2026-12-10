package com.subwayrl.agent

import android.content.Context
import org.json.JSONObject
import java.io.BufferedInputStream
import java.io.BufferedOutputStream
import java.io.DataInputStream
import java.io.DataOutputStream
import java.io.File
import java.net.InetAddress
import java.net.ServerSocket
import java.net.Socket
import java.nio.ByteBuffer

/**
 * ÖĞRENME MODU: PC ile TCP köprüsü (bkz. docs/PROTOCOL.md).
 *  - Telefon -> PC: INFO, sabit hızda (20 Hz) FRAME, ACK, LOG
 *  - PC -> telefon: ACTION (swipe), TAP, CONFIG, MODEL (dosya yükleme), PING
 * Varsayılan olarak sadece 127.0.0.1 (adb forward) dinlenir.
 */
class BridgeServer(
    private val ctx: Context,
    private val grabber: FrameGrabber,
    private val allowWifi: Boolean,
    private val onStatus: (String) -> Unit,
) : Thread("bridge") {

    @Volatile private var running = true
    private var server: ServerSocket? = null
    @Volatile private var fps = C.CONTROL_HZ

    override fun run() {
        try {
            val bindAddr = if (allowWifi) InetAddress.getByName("0.0.0.0") else InetAddress.getByName("127.0.0.1")
            server = ServerSocket(C.PORT, 1, bindAddr)
            while (running) {
                onStatus("PC bekleniyor (port ${C.PORT})")
                val s = server!!.accept()
                s.tcpNoDelay = true
                onStatus("PC bağlı")
                try {
                    serve(s)
                } catch (e: Exception) {
                    // bağlantı koptu -> yeniden bekle
                } finally {
                    try { s.close() } catch (_: Exception) {}
                }
            }
        } catch (e: Exception) {
            if (running) onStatus("Köprü hatası: ${e.message}")
        }
    }

    fun shutdown() {
        running = false
        try { server?.close() } catch (_: Exception) {}
        interrupt()
    }

    private fun serve(s: Socket) {
        val out = DataOutputStream(BufferedOutputStream(s.getOutputStream(), 1 shl 16))
        val inp = DataInputStream(BufferedInputStream(s.getInputStream(), 1 shl 16))
        val sendLock = Object()
        fun send(type: Int, payload: ByteArray) {
            synchronized(sendLock) {
                out.writeByte(type)
                out.writeInt(payload.size)
                out.write(payload)
                out.flush()
            }
        }

        val (sw, sh) = ScreenUtil.realSize(ctx)
        val info = JSONObject()
            .put("app", "SubwayRL")
            .put("protocol", C.PROTOCOL_VERSION)
            .put("screen_w", sw).put("screen_h", sh)
            .put("obs_w", C.OBS_W).put("obs_h", C.OBS_H)
            .put("gesture_service", GestureService.instance != null)
            .put("models", JSONObject().apply {
                ModelStore.dir(ctx).listFiles()?.forEach { put(it.name, it.length()) }
            })
        send(C.MSG_INFO, info.toString().toByteArray())

        // Kare gönderici: sabit hız
        val alive = booleanArrayOf(true)
        val sender = Thread {
            val obs = ByteArray(C.FRAME_BYTES)
            val buf = ByteBuffer.allocate(8 + 8 + 4 + 2 + 2 + C.FRAME_BYTES)
            var idx = 0
            var next = System.nanoTime()
            try {
                while (alive[0] && running) {
                    val period = 1_000_000_000L / fps
                    next += period
                    if (grabber.latestObs(obs)) {
                        // Zaman damgası = karenin YAKALANMA anı (gönderim anı değil): getevent
                        // ile kaydedilen insan swipe'larının hangi kareye ait olduğu buna göre
                        // belirlenir. Image.timestamp makul değilse gönderim anı kullanılır.
                        // wall_ms aynı ana göre düzeltilir (PC'deki saat eşleme farkı için).
                        val nowNs = System.nanoTime()
                        val capNs = grabber.lastObsNs
                        val age = nowNs - capNs
                        val tNs = if (capNs > 0 && age in 0..500_000_000L) capNs else nowNs
                        buf.clear()
                        buf.putLong(tNs)
                        buf.putLong(System.currentTimeMillis() - (nowNs - tNs) / 1_000_000)
                        buf.putInt(idx++)
                        buf.putShort(C.OBS_W.toShort())
                        buf.putShort(C.OBS_H.toShort())
                        buf.put(obs)
                        send(C.MSG_FRAME, buf.array())
                    }
                    val sleepNs = next - System.nanoTime()
                    if (sleepNs > 0) sleep(sleepNs / 1_000_000, (sleepNs % 1_000_000).toInt())
                    else next = System.nanoTime() // geride kaldıysak yakala
                }
            } catch (_: Exception) {
                alive[0] = false
            }
        }
        sender.start()

        try {
            while (running && alive[0]) {
                val type = inp.readUnsignedByte()
                val n = inp.readInt()
                val payload = ByteArray(n)
                inp.readFully(payload)
                when (type) {
                    C.MSG_ACTION -> {
                        val a = payload[0].toInt() and 0xff
                        GestureService.instance?.perform(a)
                            ?: send(C.MSG_LOG, "Erişilebilirlik servisi kapalı!".toByteArray())
                    }
                    C.MSG_TAP -> {
                        val bb = ByteBuffer.wrap(payload)
                        GestureService.instance?.tapNorm(bb.float, bb.float)
                    }
                    C.MSG_CONFIG -> applyConfig(JSONObject(String(payload)))
                    C.MSG_MODEL -> {
                        val bb = ByteBuffer.wrap(payload)
                        val nameLen = bb.short.toInt() and 0xffff
                        val name = String(payload, 2, nameLen)
                        val data = payload.copyOfRange(2 + nameLen, payload.size)
                        ModelStore.save(ctx, name, data)
                        send(C.MSG_ACK, name.toByteArray())
                        onStatus("Model alındı: $name")
                    }
                    C.MSG_PING -> send(C.MSG_ACK, "ping:${System.nanoTime()}".toByteArray())
                }
            }
        } finally {
            alive[0] = false
            sender.join(500)
        }
    }

    private fun applyConfig(j: JSONObject) {
        if (j.has("fps")) fps = j.getInt("fps").coerceIn(1, 60)
        if (j.has("swipe_cx")) GestureService.swipeCx = j.getDouble("swipe_cx").toFloat()
        if (j.has("swipe_cy")) GestureService.swipeCy = j.getDouble("swipe_cy").toFloat()
        if (j.has("swipe_dx")) GestureService.swipeDx = j.getDouble("swipe_dx").toFloat()
        if (j.has("swipe_dy")) GestureService.swipeDy = j.getDouble("swipe_dy").toFloat()
        if (j.has("swipe_ms")) GestureService.swipeMs = j.getLong("swipe_ms")
    }
}

object ModelStore {
    fun dir(ctx: Context): File = File(ctx.filesDir, "models").apply { mkdirs() }

    fun save(ctx: Context, name: String, data: ByteArray) {
        require(!name.contains('/') && !name.contains("..")) { "geçersiz dosya adı" }
        val tmp = File(dir(ctx), "$name.tmp")
        tmp.writeBytes(data)
        tmp.renameTo(File(dir(ctx), name))
    }

    fun ready(ctx: Context): Boolean =
        listOf("policy.onnx", "state.onnx", "meta.json").all { File(dir(ctx), it).exists() }

    fun describe(ctx: Context): String {
        if (!ready(ctx)) return "Model yok — PC'den 'deploy' ile yükleyin."
        val meta = File(dir(ctx), "meta.json")
        val t = java.text.SimpleDateFormat("dd.MM HH:mm", java.util.Locale.getDefault()).format(meta.lastModified())
        val sz = File(dir(ctx), "policy.onnx").length() / 1024
        return "Model hazır (policy ${sz} KB, yükleme: $t)"
    }
}
