package com.subwayrl.agent

import ai.onnxruntime.OnnxJavaType
import ai.onnxruntime.OnnxTensor
import ai.onnxruntime.OrtEnvironment
import ai.onnxruntime.OrtSession
import android.content.Context
import org.json.JSONObject
import java.io.File
import java.nio.ByteBuffer
import java.nio.ByteOrder
import java.nio.FloatBuffer

/**
 * UYGULAMA MODU: ajan tamamen telefonda çalışır (ONNX Runtime).
 *
 * Karar kuralı PC'deki agent.py ile birebir aynıdır:
 *   a = NOOP dışındaki en olası eylem; p[a] < min_conf ise NOOP;
 *   aynı eylem cooldown_steps içinde tekrarlanmaz.
 * Durum modeli (state.onnx) oyun bitince taps'a göre otomatik yeniden başlatır.
 */
class AgentRunner(
    private val ctx: Context,
    private val grabber: FrameGrabber,
    private val onStatus: (String) -> Unit,
) : Thread("agent") {

    @Volatile var active = false
    @Volatile private var running = true
    @Volatile var autoRestart = true

    private val env = OrtEnvironment.getEnvironment()
    private lateinit var policy: OrtSession
    private lateinit var stateNet: OrtSession
    private var minConf = 0.35f
    private var cooldown = 3
    private var confirm = 4
    private var tapIntervalMs = 1200L
    private var tapFirstDelayMs = 800L
    private var hz = C.CONTROL_HZ
    private val taps = HashMap<String, List<FloatArray>>()

    // istatistikler
    var episodes = 0; private set
    var bestSec = 0.0; private set
    var lastSec = 0.0; private set

    /**
     * Bölüm kaydı (tez deneyi E5 için): Android/data/com.subwayrl.agent/files/episodes.csv
     * PC'de: python -m subway_rl phone-stats
     */
    private fun logEpisode(sec: Double, actions: Int, inferMs: Double, latMs: Double) {
        try {
            val f = File(ctx.getExternalFilesDir(null) ?: ctx.filesDir, "episodes.csv")
            if (!f.exists()) f.writeText("time,seconds,actions,infer_ms,decision_latency_ms,model_time\n")
            val ts = java.text.SimpleDateFormat("yyyy-MM-dd HH:mm:ss", java.util.Locale.US).format(java.util.Date())
            val mt = File(ModelStore.dir(ctx), "policy.onnx").lastModified()
            f.appendText("%s,%.2f,%d,%.1f,%.1f,%d\n".format(java.util.Locale.US, ts, sec, actions, inferMs, latMs, mt))
        } catch (_: Exception) {}
    }

    fun load() {
        val d = ModelStore.dir(ctx)
        val opts = OrtSession.SessionOptions().apply {
            setIntraOpNumThreads(2)
            setOptimizationLevel(OrtSession.SessionOptions.OptLevel.ALL_OPT)
        }
        policy = env.createSession(File(d, "policy.onnx").readBytes(), opts)
        stateNet = env.createSession(File(d, "state.onnx").readBytes(), opts)
        val m = JSONObject(File(d, "meta.json").readText())
        require(m.getInt("obs_w") == C.OBS_W && m.getInt("obs_h") == C.OBS_H) { "model boyutu uyuşmuyor" }
        minConf = m.optDouble("min_conf", 0.35).toFloat()
        cooldown = m.optInt("cooldown_steps", 3)
        confirm = m.optInt("state_confirm", 4)
        tapIntervalMs = m.optLong("tap_interval_ms", 1200)
        tapFirstDelayMs = m.optLong("tap_first_delay_ms", 800)
        hz = m.optInt("control_hz", C.CONTROL_HZ)
        // Kalibrasyonla bulunan swipe geometrisi (PC: python -m subway_rl calibrate)
        m.optJSONObject("swipe")?.let { sw ->
            if (sw.has("swipe_cx")) GestureService.swipeCx = sw.getDouble("swipe_cx").toFloat()
            if (sw.has("swipe_cy")) GestureService.swipeCy = sw.getDouble("swipe_cy").toFloat()
            if (sw.has("swipe_dx")) GestureService.swipeDx = sw.getDouble("swipe_dx").toFloat()
            if (sw.has("swipe_dy")) GestureService.swipeDy = sw.getDouble("swipe_dy").toFloat()
            if (sw.has("swipe_ms")) GestureService.swipeMs = sw.getLong("swipe_ms")
        }
        taps.clear()
        m.optJSONObject("taps")?.let { t ->
            for (k in t.keys()) {
                val arr = t.getJSONArray(k)
                taps[k] = (0 until arr.length()).map {
                    val p = arr.getJSONArray(it); floatArrayOf(p.getDouble(0).toFloat(), p.getDouble(1).toFloat())
                }
            }
        }
    }

    fun shutdown() {
        running = false
        interrupt()
    }

    // ---- durum takibi (PC'deki StateTracker ile aynı)
    private var state = -1
    private var cand = -1
    private var cnt = 0
    private fun track(s: Int): Int {
        if (state < 0) { state = s; cand = s; return s }
        if (s == state) { cnt = 0; return state }
        if (s == cand) cnt++ else { cand = s; cnt = 1 }
        if (cnt >= confirm) { state = s; cnt = 0 }
        return state
    }

    override fun run() {
        val obs = ByteArray(C.FRAME_BYTES)
        val stack = Array(C.STACK) { ByteArray(C.FRAME_BYTES) }
        var stackFilled = false
        val hist = IntArray(C.HIST) { C.NOOP }
        var lastA = C.NOOP
        var since = 999
        val frameBuf = ByteBuffer.allocateDirect(C.STACK * C.FRAME_BYTES).order(ByteOrder.nativeOrder())
        val oneBuf = ByteBuffer.allocateDirect(C.FRAME_BYTES).order(ByteOrder.nativeOrder())
        val histArr = FloatArray(C.HIST * C.N_ACTIONS)
        val shapeF = longArrayOf(1, C.STACK.toLong(), C.OBS_H.toLong(), C.OBS_W.toLong(), C.OBS_C.toLong())
        val shapeS = longArrayOf(1, C.OBS_H.toLong(), C.OBS_W.toLong(), C.OBS_C.toLong())
        val shapeH = longArrayOf(1, (C.HIST * C.N_ACTIONS).toLong())

        var epStart = 0L
        var stateSince = 0L
        var lastTap = 0L
        var tapK = 0
        var inferMs = 0.0
        var latMs = 0.0      // kare yakalanması -> swipe gönderimi (karar gecikmesi)
        var epActions = 0
        var next = System.nanoTime()

        while (running) {
            val period = 1_000_000_000L / hz
            next += period
            try {
                if (!active || !grabber.latestObs(obs)) {
                    if (!active && epStart != 0L) { epStart = 0L; state = -1 }
                    next = System.nanoTime()
                    sleep(50)
                    continue
                }
                val now = System.currentTimeMillis()
                // 1) oyun durumu
                oneBuf.clear(); oneBuf.put(obs); oneBuf.flip()
                val sp = OnnxTensor.createTensor(env, oneBuf, shapeS, OnnxJavaType.UINT8).use { t ->
                    stateNet.run(mapOf("frame" to t)).use { r -> (r[0].value as Array<FloatArray>)[0] }
                }
                var raw = 0
                for (i in sp.indices) if (sp[i] > sp[raw]) raw = i
                val prevState = state
                val st = track(raw)
                if (st != prevState) stateSince = now

                if (st == C.PLAYING) {
                    if (epStart == 0L) {
                        epStart = now; stackFilled = false; epActions = 0
                        hist.fill(C.NOOP); lastA = C.NOOP; since = 999
                    }
                    // 2) kare yığını
                    if (!stackFilled) { for (s in stack) System.arraycopy(obs, 0, s, 0, C.FRAME_BYTES); stackFilled = true }
                    else {
                        val first = stack[0]
                        for (i in 0 until C.STACK - 1) stack[i] = stack[i + 1]
                        stack[C.STACK - 1] = first
                        System.arraycopy(obs, 0, first, 0, C.FRAME_BYTES)
                    }
                    frameBuf.clear(); for (s in stack) frameBuf.put(s); frameBuf.flip()
                    histArr.fill(0f)
                    for (i in 0 until C.HIST) histArr[i * C.N_ACTIONS + hist[i]] = 1f
                    val t0 = System.nanoTime()
                    val probs = OnnxTensor.createTensor(env, frameBuf, shapeF, OnnxJavaType.UINT8).use { ft ->
                        OnnxTensor.createTensor(env, FloatBuffer.wrap(histArr), shapeH).use { ht ->
                            policy.run(mapOf("frames" to ft, "history" to ht)).use { r -> (r[0].value as Array<FloatArray>)[0] }
                        }
                    }
                    inferMs = 0.9 * inferMs + 0.1 * (System.nanoTime() - t0) / 1e6
                    // 3) karar kuralı
                    var a = 1
                    for (i in 2 until C.N_ACTIONS) if (probs[i] > probs[a]) a = i
                    if (probs[a] < minConf) a = C.NOOP
                    if (a != C.NOOP && a == lastA && since < cooldown) a = C.NOOP
                    if (a != C.NOOP) {
                        GestureService.instance?.perform(a)
                        epActions++
                    }
                    val capNs = grabber.lastObsNs
                    if (capNs > 0) latMs = 0.9 * latMs + 0.1 * (System.nanoTime() - capNs) / 1e6
                    for (i in 0 until C.HIST - 1) hist[i] = hist[i + 1]
                    hist[C.HIST - 1] = a
                    if (a != C.NOOP) { lastA = a; since = 0 } else since++
                } else {
                    if (epStart != 0L) {
                        lastSec = (now - epStart) / 1000.0
                        if (lastSec > bestSec) bestSec = lastSec
                        episodes++
                        logEpisode(lastSec, epActions, inferMs, latMs)
                        epStart = 0L
                    }
                    // 4) otomatik yeniden başlatma
                    if (autoRestart && now - stateSince > tapFirstDelayMs && now - lastTap > tapIntervalMs) {
                        val pts = taps[C.STATES[st]] ?: taps["DEFAULT"]
                        if (pts != null && pts.isNotEmpty()) {
                            val p = pts[tapK++ % pts.size]
                            GestureService.instance?.tapNorm(p[0], p[1])
                            lastTap = now
                        }
                    }
                }
                val cur = if (epStart != 0L) (now - epStart) / 1000.0 else 0.0
                onStatus("${C.STATES[st]} | %.1fs | bölüm %d | en iyi %.1fs | çıkarım %.0fms, gecikme %.0fms".format(cur, episodes, bestSec, inferMs, latMs))
            } catch (e: InterruptedException) {
                break
            } catch (e: Exception) {
                onStatus("Hata: ${e.message}")
            }
            val sleepNs = next - System.nanoTime()
            if (sleepNs > 0) try { sleep(sleepNs / 1_000_000, (sleepNs % 1_000_000).toInt()) } catch (_: InterruptedException) { break }
            else next = System.nanoTime()
        }
        try { policy.close(); stateNet.close() } catch (_: Exception) {}
    }
}
