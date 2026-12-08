package com.subwayrl.agent

import android.Manifest
import android.app.Activity
import android.content.ComponentName
import android.content.Context
import android.content.Intent
import android.content.pm.PackageManager
import android.graphics.Color
import android.media.projection.MediaProjectionManager
import android.net.Uri
import android.net.wifi.WifiManager
import android.os.Build
import android.os.Bundle
import android.os.Handler
import android.os.Looper
import android.provider.Settings
import android.text.TextUtils
import android.view.Gravity
import android.view.View
import android.widget.Button
import android.widget.CheckBox
import android.widget.LinearLayout
import android.widget.ScrollView
import android.widget.TextView
import android.widget.Toast

class MainActivity : Activity() {

    private val REQ_CAPTURE = 42
    private var pendingMode = CaptureService.MODE_LEARN
    private lateinit var status: TextView
    private lateinit var perms: TextView
    private lateinit var models: TextView
    private lateinit var wifi: CheckBox
    private val ui = Handler(Looper.getMainLooper())

    override fun onCreate(savedInstanceState: Bundle?) {
        super.onCreate(savedInstanceState)
        val root = LinearLayout(this).apply {
            orientation = LinearLayout.VERTICAL
            setPadding(48, 64, 48, 48)
        }
        fun title(t: String, size: Float = 22f) = TextView(this).apply {
            text = t; textSize = size; setTextColor(Color.BLACK); setPadding(0, 24, 0, 8)
        }
        fun btn(t: String, onClick: () -> Unit) = Button(this).apply { text = t; isAllCaps = false; setOnClickListener { onClick() } }

        root.addView(title("SubwayRL Ajan", 26f))
        root.addView(TextView(this).apply { text = "Subway Surfers oynamayı öğrenen pekiştirmeli öğrenme ajanı" })

        root.addView(title("1) İzinler", 18f))
        perms = TextView(this)
        root.addView(perms)
        root.addView(btn("Erişilebilirlik servisini aç (swipe için)") {
            startActivity(Intent(Settings.ACTION_ACCESSIBILITY_SETTINGS))
        })
        root.addView(btn("Diğer uygulamaların üzerinde gösterme izni") {
            startActivity(Intent(Settings.ACTION_MANAGE_OVERLAY_PERMISSION, Uri.parse("package:$packageName")))
        })

        root.addView(title("2) Öğrenme modu", 18f))
        root.addView(TextView(this).apply {
            text = "Telefonu USB ile PC'ye bağlayın. PC'de kayıt / eğitim / DAgger / PPO komutları bu mod üzerinden çalışır."
        })
        wifi = CheckBox(this).apply { text = "Wi-Fi bağlantısına izin ver (USB yerine)" }
        root.addView(wifi)
        root.addView(btn("Öğrenme modunu başlat") { start(CaptureService.MODE_LEARN) })

        root.addView(title("3) Uygulama modu", 18f))
        models = TextView(this)
        root.addView(models)
        root.addView(TextView(this).apply {
            text = "Ajan tamamen telefonda çalışır. Başlattıktan sonra Subway Surfers'ı açın ve 'AI' düğmesine dokunun."
        })
        root.addView(btn("Uygulama modunu başlat") { start(CaptureService.MODE_AGENT) })

        root.addView(title("Durum", 18f))
        status = TextView(this).apply { textSize = 15f; setTextColor(Color.rgb(21, 101, 192)) }
        root.addView(status)
        root.addView(btn("Durdur") { startService(Intent(this, CaptureService::class.java).setAction(CaptureService.ACTION_STOP)) })

        setContentView(ScrollView(this).apply { addView(root) })

        if (Build.VERSION.SDK_INT >= 33 &&
            checkSelfPermission(Manifest.permission.POST_NOTIFICATIONS) != PackageManager.PERMISSION_GRANTED) {
            requestPermissions(arrayOf(Manifest.permission.POST_NOTIFICATIONS), 7)
        }
    }

    private val tick = object : Runnable {
        override fun run() { refresh(); ui.postDelayed(this, 700) }
    }

    override fun onResume() { super.onResume(); ui.post(tick) }
    override fun onPause() { super.onPause(); ui.removeCallbacks(tick) }

    private fun accessibilityOn(): Boolean {
        val enabled = Settings.Secure.getString(contentResolver, Settings.Secure.ENABLED_ACCESSIBILITY_SERVICES) ?: return false
        val me = ComponentName(this, GestureService::class.java).flattenToString()
        val split = TextUtils.SimpleStringSplitter(':').apply { setString(enabled) }
        return split.any { it.equals(me, ignoreCase = true) }
    }

    private fun refresh() {
        val acc = accessibilityOn()
        val ov = Settings.canDrawOverlays(this)
        perms.text = "Erişilebilirlik: ${if (acc) "✅" else "❌"}    Üstte gösterme: ${if (ov) "✅" else "❌"}"
        models.text = ModelStore.describe(this)
        var s = "Mod: ${CaptureService.mode ?: "-"}\n${CaptureService.status}"
        if (wifi.isChecked) {
            @Suppress("DEPRECATION")
            val ip = (applicationContext.getSystemService(Context.WIFI_SERVICE) as WifiManager).connectionInfo.ipAddress
            s += "\nWi-Fi: ${ip and 0xff}.${ip shr 8 and 0xff}.${ip shr 16 and 0xff}.${ip shr 24 and 0xff}:${C.PORT}"
        }
        status.text = s
    }

    private fun start(mode: String) {
        if (!accessibilityOn()) { toast("Önce erişilebilirlik servisini açın"); return }
        if (!Settings.canDrawOverlays(this)) { toast("Önce 'üstte gösterme' iznini verin"); return }
        if (mode == CaptureService.MODE_AGENT && !ModelStore.ready(this)) {
            toast("Model yok. PC'de: python -m subway_rl export && python -m subway_rl deploy"); return
        }
        if (CaptureService.mode != null) { toast("Zaten çalışıyor; önce Durdur"); return }
        pendingMode = mode
        val mpm = getSystemService(Context.MEDIA_PROJECTION_SERVICE) as MediaProjectionManager
        @Suppress("DEPRECATION")
        startActivityForResult(mpm.createScreenCaptureIntent(), REQ_CAPTURE)
    }

    @Deprecated("Activity result API")
    override fun onActivityResult(requestCode: Int, resultCode: Int, data: Intent?) {
        super.onActivityResult(requestCode, resultCode, data)
        if (requestCode != REQ_CAPTURE) return
        if (resultCode != RESULT_OK || data == null) { toast("Ekran yakalama izni reddedildi"); return }
        val i = Intent(this, CaptureService::class.java)
            .putExtra(CaptureService.EXTRA_MODE, pendingMode)
            .putExtra(CaptureService.EXTRA_CODE, resultCode)
            .putExtra(CaptureService.EXTRA_DATA, data)
            .putExtra(CaptureService.EXTRA_WIFI, wifi.isChecked)
        startForegroundService(i)
        toast(if (pendingMode == CaptureService.MODE_LEARN) "Öğrenme modu açıldı. Şimdi PC'den bağlanın." else "Subway Surfers'ı açın ve 'AI' düğmesine dokunun")
        // Oyuna geçişi kolaylaştır
        packageManager.getLaunchIntentForPackage("com.kiloo.subwaysurf")?.let { ui.postDelayed({ startActivity(it) }, 600) }
    }

    private fun toast(s: String) = Toast.makeText(this, s, Toast.LENGTH_LONG).show()
}
