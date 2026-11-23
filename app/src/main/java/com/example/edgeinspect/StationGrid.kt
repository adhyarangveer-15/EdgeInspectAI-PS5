package com.example.edgeinspect

import android.graphics.Bitmap
import android.graphics.Color

internal fun stationGrid(rotated: Bitmap): IntArray {
    val side = LivePartGate.SIDE
    val reduced = Bitmap.createScaledBitmap(rotated, side, side, true)
    val cells = IntArray(side*side)
    reduced.getPixels(cells, 0, side, 0, 0, side, side)
    if (reduced !== rotated) reduced.recycle()
    for (i in cells.indices) {
        val px = cells[i]
        cells[i] = (77 * Color.red(px) + 150 * Color.green(px) + 29 * Color.blue(px)) shr 8
    }
    return cells
}
