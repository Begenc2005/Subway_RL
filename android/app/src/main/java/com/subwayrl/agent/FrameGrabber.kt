package com.subwayrl.agent

import android.graphics.Bitmap
import android.graphics.Canvas
import android.graphics.Paint
import android.graphics.PixelFormat
import android.graphics.Rect
import android.hardware.display.DisplayManager
import android.hardware.display.VirtualDisplay
import android.media.ImageReader
import android.media.projection.MediaProjection
import android.os.Handler
import android.os.HandlerThread

/**
 * MediaProjection ile ekranı yakalar ve gözlem karesine (96x160 RGB) dönüştürür.
 *
 * ÖNEMLİ: Hem Öğrenme modunda (PC'ye gönderilen kare) hem Uygulama modunda
 * (telefondaki modele verilen kare) AYNI fonksiyon (latestObs) kullanılır.
 * Böylece eğitim ve uygulama arasında ön-işleme farkı olamaz.
 */
class FrameGrabber(
    projection: MediaProjection,
    screenW: Int,
    screenH: Int,
    dpi: Int,
) {
    private val capW = 360
    private val capH = ((360L * screenH / screenW).toInt() / 2) * 2
    private val thread = HandlerThread("grabber").apply { start() }
    private val handler = Handler(thread.looper)
    private val reader = ImageReader.newInstance(capW, capH, PixelFormat.RGBA_8888, 3)
    private val vd: VirtualDisplay
    private val lock = Object()
    private var full: Bitmap? = null
    private var fullNs = 0L
    /** latestObs()'un döndürdüğü karenin yakalanma zamanı (System.nanoTime tabanı). */
    @Volatile var lastObsNs = 0L
        private set
    @Volatile var framesSeen = 0L
        private set
    @Volatile var stopped = false
        private set

    private val small = Bitmap.createBitmap(C.OBS_W, C.OBS_H, Bitmap.Config.ARGB_8888)
    private val smallCanvas = Canvas(small)
    private val paint = Paint(Paint.FILTER_BITMAP_FLAG or Paint.ANTI_ALIAS_FLAG)
    private val pixels = IntArray(C.OBS_W * C.OBS_H)
    private val dst = Rect(0, 0, C.OBS_W, C.OBS_H)
    private val src = Rect(0, 0, capW, capH)

    init {
        // Android 14+: createVirtualDisplay'den önce callback kaydı zorunlu
        projection.registerCallback(object : MediaProjection.Callback() {
            override fun onStop() {
                stopped = true
            }
        }, handler)
        reader.setOnImageAvailableListener({ r ->
            val img = try { r.acquireLatestImage() } catch (e: Exception) { null } ?: return@setOnImageAvailableListener
            try {
                val plane = img.planes[0]
                val rowPx = plane.rowStride / plane.pixelStride
                synchronized(lock) {
                    var b = full
                    if (b == null || b.width != rowPx || b.height != capH) {
                        b = Bitmap.createBitmap(rowPx, capH, Bitmap.Config.ARGB_8888)
                        full = b
                    }
                    plane.buffer.rewind()
                    b!!.copyPixelsFromBuffer(plane.buffer)
                    fullNs = img.timestamp
                }
                framesSeen++
            } finally {
                img.close()
            }
        }, handler)
        vd = projection.createVirtualDisplay(
            "subwayrl", capW, capH, dpi,
            DisplayManager.VIRTUAL_DISPLAY_FLAG_AUTO_MIRROR,
            reader.surface, null, handler
        )
    }

    /** En son ekranı 96x160 RGB bayt dizisine (out, uzunluk FRAME_BYTES) yazar. */
    fun latestObs(out: ByteArray): Boolean {
        synchronized(lock) {
            val b = full ?: return false
            smallCanvas.drawBitmap(b, src, dst, paint)
            lastObsNs = fullNs
        }
        small.getPixels(pixels, 0, C.OBS_W, 0, 0, C.OBS_W, C.OBS_H)
        var j = 0
        for (p in pixels) {
            out[j++] = (p shr 16 and 0xff).toByte()
            out[j++] = (p shr 8 and 0xff).toByte()
            out[j++] = (p and 0xff).toByte()
        }
        return true
    }

    fun release() {
        try { vd.release() } catch (_: Exception) {}
        try { reader.close() } catch (_: Exception) {}
        thread.quitSafely()
    }
}
