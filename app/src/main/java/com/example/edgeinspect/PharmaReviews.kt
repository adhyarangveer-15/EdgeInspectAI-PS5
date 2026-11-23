package com.example.edgeinspect

import android.content.ContentValues
import android.content.Context
import android.database.sqlite.SQLiteDatabase
import android.database.sqlite.SQLiteOpenHelper

class PharmaReviews(context: Context): SQLiteOpenHelper(context,"pharma-reviews.db",null,1) {
    override fun onCreate(db: SQLiteDatabase) {
        db.execSQL("CREATE TABLE reviews (id TEXT PRIMARY KEY, opened INTEGER NOT NULL, source TEXT NOT NULL, finding TEXT NOT NULL, reviewer TEXT, signed INTEGER, disposition TEXT)")
    }
    override fun onUpgrade(db: SQLiteDatabase, old: Int, new: Int) = Unit

    fun pending(id: String, source: String, finding: String) {
        writableDatabase.insertOrThrow("reviews",null,ContentValues().apply {
            put("id",id); put("opened",System.currentTimeMillis()); put("source",source); put("finding",finding)
        })
    }
    data class Entry(val id:String,val description:String)
    fun entries(): List<Entry> = readableDatabase.rawQuery("SELECT id,source,finding,reviewer,disposition FROM reviews ORDER BY signed IS NULL DESC,opened DESC",null).use { c ->
        buildList {
            while(c.moveToNext()) {
                val status=if(c.isNull(3)) "Pending sign-off" else c.getString(4)+" · "+c.getString(3)
                add(Entry(c.getString(0),status+"\n"+c.getString(1)+" · "+c.getString(2)+" · "+c.getString(0).take(8)))
            }
        }
    }
    fun sign(id:String, reviewer:String, disposition:String):Boolean {
        require(reviewer.isNotBlank() && disposition in setOf("Checked against reference","Hold for investigation"))
        return writableDatabase.update("reviews",ContentValues().apply {
            put("reviewer",reviewer.trim());put("disposition",disposition);put("signed",System.currentTimeMillis())
        },"id=? AND signed IS NULL",arrayOf(id))==1
    }
}
