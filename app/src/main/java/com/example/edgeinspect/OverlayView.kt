package com.example.edgeinspect

import android.content.Context
import android.graphics.*
import android.util.AttributeSet
import android.view.View

class OverlayView(context: Context, attrs: AttributeSet?) : View(context, attrs) {

    private val classColors = intArrayOf(
        Color.rgb(255, 165, 0),   // mouse_bite: Orange
        Color.rgb(0, 206, 209),   // spur: Dark Turquoise
        Color.rgb(255, 20, 147),  // missing_hole: Deep Pink
        Color.rgb(255, 50, 50),   // short: Red
        Color.rgb(186, 85, 211),  // open_circuit: Medium Orchid
        Color.rgb(50, 205, 50)    // spurious_copper: Lime Green
    )

    private val boxPaint = Paint().apply {
        style = Paint.Style.STROKE
        strokeWidth = 6f
        isAntiAlias = true
    }

    private val textPaint = Paint().apply {
        color = Color.WHITE
        textSize = 12f * resources.displayMetrics.scaledDensity
        typeface = Typeface.DEFAULT_BOLD
        isAntiAlias = true
    }

    private val textBgPaint = Paint().apply {
        style = Paint.Style.FILL
        isAntiAlias = true
    }

    private var results: List<Recognition> = emptyList()

    private var sourceWidth = 0
    private var sourceHeight = 0

    private var provisional = emptyList<Recognition>()

    fun setResults(newResults: List<Recognition>, imageWidth: Int = 0, imageHeight: Int = 0,
                   checking: List<Recognition> = emptyList()) {
        provisional = checking
        sourceWidth = imageWidth
        sourceHeight = imageHeight
        results = newResults
        postInvalidate()
    }

    override fun onDraw(canvas: Canvas) {
        super.onDraw(canvas)
        if (sourceWidth == 0 || sourceHeight == 0) return
        val scale = minOf(width / sourceWidth.toFloat(), height / sourceHeight.toFloat())
        val w = sourceWidth * scale
        val h = sourceHeight * scale
        val dx = (width - w) / 2
        val dy = (height - h) / 2

        for (det in results + provisional) {
            val color = if (det.classId in classColors.indices) {
                classColors[det.classId]
            } else {
                Color.RED
            }

            boxPaint.color = color
            textBgPaint.color = color

            val left = det.x1 * w + dx
            val top = det.y1 * h + dy
            val right = det.x2 * w + dx
            val bottom = det.y2 * h + dy

            // Draw bounding box
            canvas.drawRect(left, top, right, bottom, boxPaint)

            // Draw defect label badge
            val labelText = (if (det in provisional) "Checking " else "") + det.label.replace('_', ' ')
            val textBounds = Rect()
            textPaint.getTextBounds(labelText, 0, labelText.length, textBounds)

            val badgeHeight = textBounds.height() + 16
            val badgeWidth = textBounds.width() + 20
            val badgeTop = if (top - badgeHeight < 0) top else top - badgeHeight
            val badgeBottom = badgeTop + badgeHeight
            val badgeLeft = left.coerceAtMost((width - badgeWidth).coerceAtLeast(0).toFloat())

            canvas.drawRect(badgeLeft, badgeTop, badgeLeft + badgeWidth, badgeBottom, textBgPaint)
            canvas.drawText(labelText, badgeLeft + 10, badgeBottom - 8, textPaint)
        }
    }
}
