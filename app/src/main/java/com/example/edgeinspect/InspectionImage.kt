package com.example.edgeinspect

import android.content.ContentResolver
import android.graphics.Bitmap
import android.graphics.BitmapFactory
import android.graphics.Matrix
import android.graphics.Rect
import android.net.Uri
import androidx.exifinterface.media.ExifInterface

internal fun decodeInspectionImage(contentResolver: ContentResolver, uri: Uri): Bitmap? {
    val bounds = BitmapFactory.Options().apply { inJustDecodeBounds = true }
    if (contentResolver.openInputStream(uri)?.use {
        BitmapFactory.decodeStream(it, null, bounds)
        bounds.outWidth > 0 && bounds.outHeight > 0
    } != true) return null

    var sampleSize = 1
    while (bounds.outWidth / sampleSize > 2048 || bounds.outHeight / sampleSize > 2048) {
        sampleSize *= 2
    }
    val options = BitmapFactory.Options().apply { inSampleSize = sampleSize }
    val bitmap = contentResolver.openInputStream(uri)?.use {
        BitmapFactory.decodeStream(it, null, options)
    } ?: return null
    val exif = try {
        contentResolver.openInputStream(uri)?.use { ExifInterface(it) }
    } catch (_: java.io.IOException) {
        null // Some supported bitmap formats have no EXIF container.
    }
    if (exif == null || (!exif.isFlipped && exif.rotationDegrees == 0)) return bitmap
    val matrix = Matrix().apply {
        if (exif.isFlipped) postScale(-1f, 1f)
        postRotate(exif.rotationDegrees.toFloat())
    }
    return Bitmap.createBitmap(bitmap, 0, 0, bitmap.width, bitmap.height, matrix, false)
        .also { if (it !== bitmap) bitmap.recycle() }
}

internal fun orientedFrame(bitmap: Bitmap, crop: Rect, degrees: Int): Bitmap {
    val matrix = Matrix().apply { postRotate(degrees.toFloat()) }
    return Bitmap.createBitmap(bitmap, crop.left, crop.top, crop.width(), crop.height(), matrix, false)
}
