package com.subwayrl.agent

import android.annotation.SuppressLint
import android.content.Context
import android.graphics.Color
import android.graphics.PixelFormat
import android.graphics.drawable.GradientDrawable
import android.os.Handler
import android.os.Looper
import android.provider.Settings
import android.view.Gravity
import android.view.MotionEvent
import android.view.WindowManager
import android.widget.TextView
import kotlin.math.abs

/**
 * Oyunun üstünde duran küçük, sürüklenebilir "AI" düğmesi.
 * Uygulama modunda: dokununca ajanı başlatır / durdurur.
 *
 * ÖNEMLİ: Düğme ekran görüntüsüne de girer. Eğitim (öğrenme modu) ile uygulama
 * modunda AYNI görünmesi için metni/rengi hiç değişmez ve konumu kaydedilir.
 * Ayrıntılı durum bildirimde gösterilir.
 */
class Overlay(private val ctx: Context, private val clickable: Boolean, private val onClick: () -> Unit) {
    private val wm = ctx.getSystemService(Context.WINDOW_SERVICE) as WindowManager
    private val main = Handler(Looper.getMainLooper())
    private var view: TextView? = null
    private val lp = WindowManager.LayoutParams(
        WindowManager.LayoutParams.WRAP_CONTENT,
        WindowManager.LayoutParams.WRAP_CONTENT,
        WindowManager.LayoutParams.TYPE_APPLICATION_OVERLAY,
        WindowManager.LayoutParams.FLAG_NOT_FOCUSABLE or WindowManager.LayoutParams.FLAG_LAYOUT_NO_LIMITS,
        PixelFormat.TRANSLUCENT
    ).apply {
        gravity = Gravity.TOP or Gravity.START
        val sp = ctx.getSharedPreferences("overlay", Context.MODE_PRIVATE)
        x = sp.getInt("x", 8); y = sp.getInt("y", 400)
    }

    private fun savePos() {
        ctx.getSharedPreferences("overlay", Context.MODE_PRIVATE).edit().putInt("x", lp.x).putInt("y", lp.y).apply()
    }

    @SuppressLint("ClickableViewAccessibility")
    fun show() {
        if (!Settings.canDrawOverlays(ctx) || view != null) return
        main.post {
            val tv = TextView(ctx).apply {
                textSize = 11f
                setTextColor(Color.WHITE)
                setPadding(18, 10, 18, 10)
                background = GradientDrawable().apply { cornerRadius = 24f; setColor(0xCC1565C0.toInt()) }
                text = "AI"
                alpha = 0.85f
            }
            var sx = 0f; var sy = 0f; var ox = 0; var oy = 0; var moved = false
            tv.setOnTouchListener { _, e ->
                when (e.action) {
                    MotionEvent.ACTION_DOWN -> { sx = e.rawX; sy = e.rawY; ox = lp.x; oy = lp.y; moved = false; true }
                    MotionEvent.ACTION_MOVE -> {
                        val dx = e.rawX - sx; val dy = e.rawY - sy
                        if (abs(dx) + abs(dy) > 12) moved = true
                        lp.x = ox + dx.toInt(); lp.y = oy + dy.toInt()
                        wm.updateViewLayout(tv, lp); true
                    }
                    MotionEvent.ACTION_UP -> { if (moved) savePos() else if (clickable) onClick(); true }
                    else -> false
                }
            }
            wm.addView(tv, lp)
            view = tv
        }
    }

    fun hide() {
        main.post {
            view?.let { try { wm.removeView(it) } catch (_: Exception) {} }
            view = null
        }
    }
}
