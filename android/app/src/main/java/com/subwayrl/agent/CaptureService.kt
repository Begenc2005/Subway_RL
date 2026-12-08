package com.subwayrl.agent

import android.app.Activity
import android.app.Notification
import android.app.NotificationChannel
import android.app.NotificationManager
import android.app.PendingIntent
import android.app.Service
import android.content.Context
import android.content.Intent
import android.content.pm.ServiceInfo
import android.media.projection.MediaProjection
import android.media.projection.MediaProjectionManager
import android.os.Build
import android.os.IBinder
import android.os.PowerManager

/**
 * Ön plan servisi: ekran yakalamayı tutar ve seçilen modu çalıştırır.
 *   MODE_LEARN : BridgeServer (PC ile öğrenme / kayıt / PC'den oynatma)
 *   MODE_AGENT : AgentRunner (telefonda bağımsız ajan) + "AI" düğmesi
 */
class CaptureService : Service() {

    companion object {
        const val MODE_LEARN = "learn"
        const val MODE_AGENT = "agent"
        const val EXTRA_MODE = "mode"
        const val EXTRA_CODE = "code"
        const val EXTRA_DATA = "data"
        const val EXTRA_WIFI = "wifi"
        const val ACTION_STOP = "com.subwayrl.agent.STOP"
        const val ACTION_TOGGLE = "com.subwayrl.agent.TOGGLE"
        private const val CH = "subwayrl"
        private const val NID = 1

        @Volatile var status: String = "Kapalı"
        @Volatile var mode: String? = null
    }

    private var projection: MediaProjection? = null
    private var grabber: FrameGrabber? = null
    private var bridge: BridgeServer? = null
    private var agent: AgentRunner? = null
    private var overlay: Overlay? = null
    private var wake: PowerManager.WakeLock? = null
    private var lastNotif = 0L

    override fun onBind(intent: Intent?): IBinder? = null

    override fun onStartCommand(intent: Intent?, flags: Int, startId: Int): Int {
        when (intent?.action) {
            ACTION_STOP -> { stopSelf(); return START_NOT_STICKY }
            ACTION_TOGGLE -> { toggleAgent(); return START_NOT_STICKY }
        }
        if (projection != null || intent == null) return START_NOT_STICKY
        val m = intent.getStringExtra(EXTRA_MODE) ?: MODE_LEARN
        val code = intent.getIntExtra(EXTRA_CODE, Activity.RESULT_CANCELED)
        @Suppress("DEPRECATION")
        val data: Intent? = if (Build.VERSION.SDK_INT >= 33) intent.getParcelableExtra(EXTRA_DATA, Intent::class.java)
                            else intent.getParcelableExtra(EXTRA_DATA)
        createChannel()
        val n = notif(if (m == MODE_LEARN) "Öğrenme modu başlatılıyor" else "Uygulama modu: 'AI' düğmesine dokunun")
        if (Build.VERSION.SDK_INT >= 29) startForeground(NID, n, ServiceInfo.FOREGROUND_SERVICE_TYPE_MEDIA_PROJECTION)
        else startForeground(NID, n)

        val mpm = getSystemService(Context.MEDIA_PROJECTION_SERVICE) as MediaProjectionManager
        val proj = data?.let { mpm.getMediaProjection(code, it) }
        if (proj == null) { setStatus("Ekran yakalama izni alınamadı"); stopSelf(); return START_NOT_STICKY }
        projection = proj
        val (w, h) = ScreenUtil.realSize(this)
        grabber = FrameGrabber(proj, w, h, ScreenUtil.densityDpi(this))
        wake = (getSystemService(Context.POWER_SERVICE) as PowerManager)
            .newWakeLock(PowerManager.PARTIAL_WAKE_LOCK, "subwayrl:run").apply { acquire(6 * 60 * 60 * 1000L) }
        mode = m

        if (m == MODE_LEARN) {
            bridge = BridgeServer(this, grabber!!, intent.getBooleanExtra(EXTRA_WIFI, false)) { setStatus(it) }.apply { start() }
            overlay = Overlay(this, clickable = false) {}.apply { show() }
        } else {
            try {
                agent = AgentRunner(this, grabber!!) { setStatus(it) }.apply { load(); start() }
                overlay = Overlay(this, clickable = true) { toggleAgent() }.apply { show() }
                setStatus("Hazır — oyunu açın ve 'AI' düğmesine dokunun")
            } catch (e: Exception) {
                setStatus("Model yüklenemedi: ${e.message}")
                stopSelf()
            }
        }
        return START_NOT_STICKY
    }

    private fun toggleAgent() {
        val a = agent ?: return
        a.active = !a.active
        setStatus(if (a.active) "Ajan çalışıyor" else "Ajan durdu (bölüm ${a.episodes}, en iyi %.1fs)".format(a.bestSec))
    }

    private fun setStatus(s: String) {
        status = s
        val now = System.currentTimeMillis()
        if (now - lastNotif > 1000) {
            lastNotif = now
            (getSystemService(Context.NOTIFICATION_SERVICE) as NotificationManager).notify(NID, notif(s))
        }
    }

    private fun createChannel() {
        val nm = getSystemService(Context.NOTIFICATION_SERVICE) as NotificationManager
        nm.createNotificationChannel(NotificationChannel(CH, "SubwayRL", NotificationManager.IMPORTANCE_LOW))
    }

    private fun notif(text: String): Notification {
        val stop = PendingIntent.getService(this, 1, Intent(this, CaptureService::class.java).setAction(ACTION_STOP),
            PendingIntent.FLAG_IMMUTABLE)
        val open = PendingIntent.getActivity(this, 0, Intent(this, MainActivity::class.java), PendingIntent.FLAG_IMMUTABLE)
        val b = Notification.Builder(this, CH)
            .setSmallIcon(android.R.drawable.ic_media_play)
            .setContentTitle(if (mode == MODE_AGENT) "SubwayRL — Uygulama modu" else "SubwayRL — Öğrenme modu")
            .setContentText(text)
            .setOngoing(true)
            .setOnlyAlertOnce(true)
            .setContentIntent(open)
            .addAction(Notification.Action.Builder(null, "Durdur", stop).build())
        if (mode == MODE_AGENT) {
            val tog = PendingIntent.getService(this, 2, Intent(this, CaptureService::class.java).setAction(ACTION_TOGGLE),
                PendingIntent.FLAG_IMMUTABLE)
            b.addAction(Notification.Action.Builder(null, "Ajan Başlat/Durdur", tog).build())
        }
        return b.build()
    }

    override fun onDestroy() {
        bridge?.shutdown()
        agent?.shutdown()
        overlay?.hide()
        grabber?.release()
        try { projection?.stop() } catch (_: Exception) {}
        try { wake?.release() } catch (_: Exception) {}
        projection = null
        mode = null
        status = "Kapalı"
        super.onDestroy()
    }
}
