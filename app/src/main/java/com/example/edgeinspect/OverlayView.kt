package com.example.edgeinspect

import android.content.Context
import android.graphics.*
import android.util.AttributeSet
import android.view.View

class OverlayView(context: Context, attrs: AttributeSet?) : View(context, attrs) {

    private val classColors = intArrayOf(
        Color.rgb(255, 165, 0),   // 0: Orange
        Color.rgb(0, 175, 185),   // 1: Teal
        Color.rgb(235, 20, 130),  // 2: Magenta
        Color.rgb(220, 45, 45),   // 3: Crimson
        Color.rgb(156, 75, 201),  // 4: Orchid
        Color.rgb(40, 175, 65),   // 5: Green
        Color.rgb(30, 115, 210),  // 6: Cobalt
        Color.rgb(185, 95, 25),   // 7: Rust
        Color.rgb(0, 130, 105),   // 8: Pine
        Color.rgb(170, 50, 120),  // 9: Plum
        Color.rgb(200, 125, 0)    // 10: Amber (unclassified / review)
    )

    private val boxPaint = Paint().apply {
        style = Paint.Style.STROKE
        strokeWidth = 6f
        isAntiAlias = true
    }

    private val provisionalPaint = Paint().apply {
        style = Paint.Style.STROKE
        strokeWidth = 5f
        color = Color.rgb(217, 119, 6)
        pathEffect = DashPathEffect(floatArrayOf(14f, 10f), 0f)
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

        fun drawBox(det: Recognition, strokePaint: Paint, badgeColor: Int, labelText: String) {
            val left = det.x1 * w + dx
            val top = det.y1 * h + dy
            val right = det.x2 * w + dx
            val bottom = det.y2 * h + dy

            canvas.drawRect(left, top, right, bottom, strokePaint)

            val textBounds = Rect()
            textPaint.getTextBounds(labelText, 0, labelText.length, textBounds)

            val badgeHeight = textBounds.height() + 16
            val badgeWidth = textBounds.width() + 20
            val badgeTop = if (top - badgeHeight < 0) top else top - badgeHeight
            val badgeBottom = badgeTop + badgeHeight
            val badgeLeft = left.coerceAtMost((width - badgeWidth).coerceAtLeast(0).toFloat())

            textBgPaint.color = badgeColor
            canvas.drawRect(badgeLeft, badgeTop, badgeLeft + badgeWidth, badgeBottom, textBgPaint)
            canvas.drawText(labelText, badgeLeft + 10, badgeBottom - 8, textPaint)
        }

        for (det in results) {
            val color = if (det.classId in classColors.indices) {
                classColors[det.classId]
            } else {
                Color.RED
            }
            boxPaint.color = color
            val pct = (det.confidence * 100f).toInt().coerceIn(0, 100)
            val labelText = "${det.label.replace('_', ' ')} · $pct%"
            drawBox(det, boxPaint, color, labelText)
        }
        for (det in provisional) {
            val labelText = "Checking ${det.label.replace('_', ' ')}"
            drawBox(det, provisionalPaint, Color.rgb(217, 119, 6), labelText)
        }
    }
}
