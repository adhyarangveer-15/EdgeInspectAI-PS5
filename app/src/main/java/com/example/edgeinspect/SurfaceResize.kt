package com.example.edgeinspect

import android.graphics.Bitmap

internal class InsufficientSurfaceDetail : IllegalArgumentException(
    "No visible surface detail. Reframe the part and repeat inspection."
)

internal fun hasSurfaceDetail(pixels: IntArray, width: Int): Boolean {
    fun edge(a: Int, b: Int): Boolean {
        for (shift in 0..16 step 8) {
            if (kotlin.math.abs(((a ushr shift) and 255) - ((b ushr shift) and 255)) > 8) return true
        }
        return false
    }
    var count = 0
    val minEdges = pixels.size / 64
    for (i in pixels.indices) {
        if (i % width != 0 && edge(pixels[i], pixels[i - 1])) {
            count++
            if (count >= minEdges) return true
        }
        if (i >= width && edge(pixels[i], pixels[i - width])) {
            count++
            if (count >= minEdges) return true
        }
    }
    return false
}

/** Average each destination pixel's source footprint, including fractional edge pixels. */
internal fun areaPixels(image: Bitmap, size: Int, output: IntArray) {
    val w = image.width
    val h = image.height
    require(w >= size && h >= size && output.size == size * size)
    val row = IntArray(w)
    val sums = LongArray(size * 3)
    val area = w.toLong() * h
    for (dy in 0 until size) {
        sums.fill(0)
        val top = dy * h
        val bottom = top + h
        for (sy in top / size..(bottom - 1) / size) {
            image.getPixels(row, 0, w, 0, sy, w, 1)
            val wy = minOf(bottom, (sy + 1) * size) - maxOf(top, sy * size)
            for (dx in 0 until size) {
                val left = dx * w
                val right = left + w
                var red = 0L
                var green = 0L
                var blue = 0L
                for (sx in left / size..(right - 1) / size) {
                    val wx = minOf(right, (sx + 1) * size) - maxOf(left, sx * size)
                    val color = row[sx]
                    red += ((color ushr 16) and 255) * wx
                    green += ((color ushr 8) and 255) * wx
                    blue += (color and 255) * wx
                }
                sums[3 * dx] += red * wy
                sums[3 * dx + 1] += green * wy
                sums[3 * dx + 2] += blue * wy
            }
        }
        for (x in 0 until size) {
            fun channel(c: Int) = ((sums[3*x+c] + area/2) / area).toInt()
            output[dy*size+x] = android.graphics.Color.rgb(channel(0), channel(1), channel(2))
        }
    }
}
