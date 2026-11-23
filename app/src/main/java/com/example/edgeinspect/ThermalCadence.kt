package com.example.edgeinspect

/** Minimum interval between camera inferences. Preview and still-image inspection run independently. */
class ThermalCadence {
    var lastFrameMs = Long.MIN_VALUE
        private set
    var intervalMs = 0L
        private set
    private var lastHotMs = Long.MIN_VALUE

    fun accept(now: Long, status: Int): Boolean {
        val requested = when {
            status >= 5 -> 1500L
            status >= 4 -> 800L
            status >= 3 -> 400L
            status >= 2 -> 200L
            else -> 0L
        }
        if (requested >= intervalMs) {
            intervalMs = requested
            lastHotMs = now
        } else if (now - lastHotMs >= 10000L) {
            intervalMs = requested
            lastHotMs = now
        }
        if (lastFrameMs != Long.MIN_VALUE && now-lastFrameMs < intervalMs) return false
        lastFrameMs=now
        return true
    }
}
