package com.subwayrl.agent

import android.accessibilityservice.AccessibilityService
import android.accessibilityservice.GestureDescription
import android.content.Intent
import android.graphics.Path
import android.view.accessibility.AccessibilityEvent

/**
 * Erişilebilirlik servisi: oyuna swipe / dokunma enjekte eder (root gerekmez).
 * Ekran içeriğini OKUMAZ; ekran görüntüsü MediaProjection ile alınır.
 */
class GestureService : AccessibilityService() {

    companion object {
        @Volatile
        var instance: GestureService? = null

        /** Swipe geometrisi (ekran oranı). Gerekirse PC'den CONFIG ile değiştirilebilir. */
        @Volatile var swipeCx = 0.5f
        @Volatile var swipeCy = 0.55f
        @Volatile var swipeDx = 0.22f
        @Volatile var swipeDy = 0.12f
        @Volatile var swipeMs = 50L
    }

    override fun onServiceConnected() {
        instance = this
    }

    override fun onUnbind(intent: Intent?): Boolean {
        instance = null
        return super.onUnbind(intent)
    }

    override fun onDestroy() {
        instance = null
        super.onDestroy()
    }

    override fun onAccessibilityEvent(event: AccessibilityEvent?) {}
    override fun onInterrupt() {}

    private fun screen(): Pair<Float, Float> {
        val m = resources.displayMetrics
        val (w, h) = ScreenUtil.realSize(this)
        return Pair(if (w > 0) w.toFloat() else m.widthPixels.toFloat(), if (h > 0) h.toFloat() else m.heightPixels.toFloat())
    }

    /** Eylem kodunu (C.LEFT ...) oyuna uygular. */
    fun perform(action: Int): Boolean {
        val (w, h) = screen()
        val cx = w * swipeCx
        val cy = h * swipeCy
        val dx = w * swipeDx
        val dy = h * swipeDy
        return when (action) {
            C.LEFT -> swipe(cx + dx / 2, cy, cx - dx / 2, cy)
            C.RIGHT -> swipe(cx - dx / 2, cy, cx + dx / 2, cy)
            C.UP -> swipe(cx, cy + dy / 2, cx, cy - dy / 2)
            C.DOWN -> swipe(cx, cy - dy / 2, cx, cy + dy / 2)
            C.HOVER -> doubleTap(cx, cy)
            else -> true
        }
    }

    fun swipe(x1: Float, y1: Float, x2: Float, y2: Float, ms: Long = swipeMs): Boolean {
        val p = Path().apply { moveTo(x1, y1); lineTo(x2, y2) }
        val g = GestureDescription.Builder()
            .addStroke(GestureDescription.StrokeDescription(p, 0, ms))
            .build()
        return dispatchGesture(g, null, null)
    }

    /** Normalize (0..1) koordinatta dokunma. */
    fun tapNorm(x: Float, y: Float): Boolean {
        val (w, h) = screen()
        return tap(x * w, y * h)
    }

    fun tap(x: Float, y: Float): Boolean {
        val p = Path().apply { moveTo(x, y) }
        val g = GestureDescription.Builder()
            .addStroke(GestureDescription.StrokeDescription(p, 0, 40))
            .build()
        return dispatchGesture(g, null, null)
    }

    fun doubleTap(x: Float, y: Float): Boolean {
        val p1 = Path().apply { moveTo(x, y) }
        val p2 = Path().apply { moveTo(x, y) }
        val g = GestureDescription.Builder()
            .addStroke(GestureDescription.StrokeDescription(p1, 0, 40))
            .addStroke(GestureDescription.StrokeDescription(p2, 120, 40))
            .build()
        return dispatchGesture(g, null, null)
    }
}
