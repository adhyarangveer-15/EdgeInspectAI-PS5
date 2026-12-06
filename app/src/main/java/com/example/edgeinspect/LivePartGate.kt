package com.example.edgeinspect

import kotlin.math.abs

/** Fixed-camera station: sample one grayscale value per grid cell on the analyzer thread. */
class LivePartGate {
    companion object { const val SIDE = 32 }
    private var background: IntArray? = null
    private val changed = BooleanArray(SIDE * SIDE)
    private data class Track(val box: Recognition, val frames: Int)
    private var previous = emptyList<Track>()

    fun calibrate(frame: IntArray) {
        require(frame.size == changed.size)
        background = frame.copyOf()
        previous = emptyList()
    }

    fun hasPart(frame: IntArray): Boolean {
        val reference = background ?: return false
        require(frame.size == reference.size)
        val delta = IntArray(frame.size) { frame[it] - reference[it] }
        val exposure = delta.sortedArray()[delta.size / 2]
        for (i in changed.indices) {
            changed[i] = abs(delta[i] - exposure) >= 22 || abs(delta[i]) >= 30 && abs(exposure) < 18
        }
        val present = changed.count { it } >= 32
        if (!present) previous = emptyList()
        return present
    }

    fun resetTracks() { previous = emptyList() }

    fun provisional(): List<Recognition> = previous.filter { it.frames < 3 }.map { it.box }

    fun confirmed(boxes: List<Recognition>, smooth: Boolean = true): List<Recognition> {
        val available = previous.toMutableList()
        previous = boxes.sortedByDescending { it.confidence }.filter { box ->
            val left = (box.x1 * SIDE).toInt().coerceIn(0, SIDE-1)
            val top = (box.y1 * SIDE).toInt().coerceIn(0, SIDE-1)
            val right = (box.x2 * SIDE).toInt().coerceIn(left, SIDE-1)
            val bottom = (box.y2 * SIDE).toInt().coerceIn(top, SIDE-1)
            (top..bottom).any { y -> (left..right).any { x -> changed[y*SIDE+x] } }
        }.map { box ->
            val best = available.filter { it.box.label == box.label }.maxByOrNull { overlap(it.box, box) }
            if (!smooth) Track(box, 3)
            else if (best != null && overlap(best.box, box) >= .25f) {
                available.remove(best)
                Track(box, minOf(3, best.frames + 1))
            } else Track(box, 1)
        }
        return previous.filter { it.frames >= 3 }.map { it.box }
    }

    private fun overlap(a: Recognition, b: Recognition): Float {
        val w = (minOf(a.x2,b.x2) - maxOf(a.x1,b.x1)).coerceAtLeast(0f)
        val h = (minOf(a.y2,b.y2) - maxOf(a.y1,b.y1)).coerceAtLeast(0f)
        val union = (a.x2-a.x1)*(a.y2-a.y1) + (b.x2-b.x1)*(b.y2-b.y1) - w*h
        return if (union > 0) w*h/union else 0f
    }
}
