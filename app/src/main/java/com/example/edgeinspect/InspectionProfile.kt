package com.example.edgeinspect

import android.content.Context
import android.content.Intent
import android.content.IntentFilter
import android.os.BatteryManager
import android.os.Build
import android.os.Debug
import android.os.Handler
import android.os.HandlerThread
import android.os.PowerManager
import android.os.Process
import android.os.SystemClock
import org.json.JSONObject
import java.io.File

/** Opt-in engineering trace. Frame records contain timing and counts only. */
class InspectionProfile(private val context: Context) : AutoCloseable {
    private val thread = HandlerThread("inspection-profile").apply { start() }
    private val worker = Handler(thread.looper)
    private val destination = File(context.filesDir, "inspection-profile.jsonl")
    private val writer = destination.bufferedWriter()
    @Volatile private var closed = false
    private val battery = context.getSystemService(BatteryManager::class.java)
    private val power = context.getSystemService(PowerManager::class.java)
    private var lastWall = SystemClock.elapsedRealtime()
    private var lastCpu = Process.getElapsedCpuTime()
    private val sample = object : Runnable {
        override fun run() {
            if (closed) return
            val now = SystemClock.elapsedRealtime()
            val cpu = Process.getElapsedCpuTime()
            val status = context.registerReceiver(null, IntentFilter(Intent.ACTION_BATTERY_CHANGED))
            val mem = Debug.MemoryInfo().also { Debug.getMemoryInfo(it) }
            val current = battery.getIntProperty(BatteryManager.BATTERY_PROPERTY_CURRENT_NOW)
            val rss = File("/proc/self/status").useLines { lines -> lines.firstOrNull { it.startsWith("VmHWM:") } }
            val peakKb = rss?.substringAfter(':')?.trim()?.substringBefore(' ')?.toLongOrNull()
            val data = JSONObject().put("kind","system").put("boot_ms",now)
                .put("pss_kib",mem.totalPss).put("peak_rss_kib",peakKb)
                .put("thermal_status",if (Build.VERSION.SDK_INT >= 29) power.currentThermalStatus else null)
                .put("battery_tenths_C",status?.getIntExtra(BatteryManager.EXTRA_TEMPERATURE,-1))
                .put("voltage_mV",status?.getIntExtra(BatteryManager.EXTRA_VOLTAGE,-1))
                .put("plug",status?.getIntExtra(BatteryManager.EXTRA_PLUGGED,-1))
                .put("charge_uAh",battery.getIntProperty(BatteryManager.BATTERY_PROPERTY_CHARGE_COUNTER).takeUnless { it == Int.MIN_VALUE })
                .put("battery_percent",battery.getIntProperty(BatteryManager.BATTERY_PROPERTY_CAPACITY))
                .put("current_uA",current.takeUnless { it == Int.MIN_VALUE })
            if (now > lastWall) data.put("process_cpu_percent_one_core",100.0*(cpu-lastCpu)/(now-lastWall))
            write(data)
            lastWall=now
            lastCpu=cpu
            worker.postDelayed(this, 2000)
        }
    }
    init { worker.post(sample) }
    private fun write(event: JSONObject) {
        writer.write(event.toString())
        writer.newLine()
        writer.flush()
    }
    @Synchronized fun event(kind: String, vararg fields: Pair<String,Any?>) {
        if (closed) return
        val data = JSONObject().put("kind",kind).put("boot_ms",SystemClock.elapsedRealtime())
        for ((k,v) in fields) data.put(k,v)
        worker.post { write(data) }
    }
    @Synchronized override fun close() {
        if (closed) return
        closed=true
        worker.removeCallbacks(sample)
        worker.post { writer.close(); thread.quitSafely() }
    }
}
