package com.example.edgeinspect

import java.util.Locale

/** Local demonstration procedures. A site can replace these after its own QC review. */
data class InspectionSop(val id: String, val verify: String, val hold: String) {
    companion object {
        fun retrieve(domain: String, label: String?): InspectionSop = when (domain to label) {
            "PCB" to "missing_hole" -> InspectionSop("PCB-HOLE","Locate the expected hole centre on the board drawing. Compare the annulus and hole opening under magnification.","Hold the board for hole-location and continuity checks.")
            "PCB" to "short" -> InspectionSop("PCB-BRIDGE","Trace the marked copper bridge between adjacent nets on the board drawing.","Segregate the board for an isolated electrical continuity test.")
            "STEEL" to "scratches" -> InspectionSop("STL-SCR","Reinspect the marked line under transverse illumination and record its direction relative to rolling.","Tag the strip position for depth and finish review.")
            "packaging" to "broken wall" -> InspectionSop("PKG-WALL","Rotate the indicated wall region under side lighting and compare its edge with an intact container.","Isolate the container for the packaging integrity procedure.")
            "textile" to "hole" -> InspectionSop("FAB-HOLE","Use transmitted light at the marked weave position and compare with the reference swatch.","Mark the roll length for fabric inspection.")
            "pharma" to "imprint defect" -> InspectionSop("TAB-MARK","Compare the indicated imprint face and orientation with the authorized batch reference.","Segregate the unit for batch identification review.")
            else -> forDomain(domain)
        }
        fun forDomain(key: String) = when (key) {
            "PCB" -> InspectionSop("PCB-01","Compare the marked copper track and hole against the board drawing.","Quarantine the board for electrical continuity inspection.")
            "STEEL" -> InspectionSop("STL-01","Reinspect the marked strip region under cross-light and compare it with the surface reference.","Tag the strip position and hold it for surface review.")
            "textile" -> InspectionSop("FAB-01","Compare the indicated weave direction and texture with the approved swatch.","Mark the roll and hold the indicated length for review.")
            "packaging" -> InspectionSop("PKG-01","Inspect the indicated wall or closure against an intact reference pack.","Isolate the pack for the site's seal integrity test.")
            "automotive" -> InspectionSop("AUT-01","Compare the indicated component face with the specified drawing and finish.","Segregate the component for dimensional or surface inspection.")
            "pharma" -> InspectionSop("TAB-01","Compare the indicated imprint and visible surface against the batch reference.","Segregate the suspect unit for authorized batch review.")
            else -> error("Unknown inspection domain: $key")
        }
    }
    fun evidence(findings: List<Recognition>, priority: String): String {
        val rank = mapOf("CRITICAL" to 3,"MAJOR" to 2,"MINOR" to 1)
        val regions=findings.take(3).joinToString("; ") {
            String.format(Locale.US,"%s %.2f box[%.2f,%.2f,%.2f,%.2f]",it.label,it.confidence,it.x1,it.y1,it.x2,it.y2)
        }
        return "Priority $priority (ordinal ${rank[priority] ?: 0}/3). Normalized XYXY: ${regions.ifEmpty { "no flagged region" }}."
    }
    fun prompt(findings: List<Recognition>, priority: String, reversed: Boolean): String {
        val hit=findings.firstOrNull()
        val box=hit?.let { listOf(it.x1,it.y1,it.x2,it.y2).joinToString(",") { v -> (v*100).toInt().toString() } }
        val choices = if (reversed) "Yes=HOLD, No=CHECK" else "No=CHECK, Yes=HOLD"
        return "<|begin_of_text|><|start_header_id|>user<|end_header_id|>\n\nQC $id ${hit?.label ?: "clear"} ${box.orEmpty()}\n$choices. Severity label: $priority. Does that label say CRITICAL? Reply yes or no.<|eot_id|><|start_header_id|>assistant<|end_header_id|>\n\n"
    }

    fun semanticChoice(raw:String):String? {
        val word=raw.trim().removeSuffix("<|eot_id|>").trim().trimEnd('.',')',':').uppercase(Locale.US)
        return when(word) { "YES" -> "hold"; "NO" -> "verify"; else -> null }
    }

    fun agreedChoice(first: String, second: String): String =
        if (semanticChoice(first) != null && semanticChoice(first) == semanticChoice(second)) first else ""

    fun selectedAction(raw:String,findings:List<Recognition>,priority:String):Pair<Boolean,String> {
        // Only the site's pre-approved first action can be attributed to the model.
        val expected = if (priority == "CRITICAL") "hold" else "verify"
        val eligible = semanticChoice(raw)?.takeIf { it == expected }
        val letter=when(eligible) { "hold" -> "B"; "verify" -> "A"; else -> "" }
        return selected(letter,findings,priority)
    }
    fun selected(raw: String, findings: List<Recognition>, priority: String, reversed: Boolean=false): Pair<Boolean,String> {
        val actions=if (findings.isEmpty()) listOf("Recheck lighting and focus.","Hold for manual comparison with a known-good reference.") else listOf(verify,hold)
        val display=if(reversed) actions.reversed() else actions
        val response=raw.trim().removeSuffix("<|eot_id|>").trim().removeSuffix(".")
        val index=actions.indices.firstOrNull { i ->
            val choice=if(i==0) "A" else "B"
            val action=display[i].removeSuffix(".")
            response.equals(choice,ignoreCase=true) || response.equals("$choice)",ignoreCase=true) ||
                response.equals("$choice) $action",ignoreCase=true) || response.equals("$choice = $action",ignoreCase=true)
        }
        val semantic=index?.let { if(reversed) 1-it else it }
        val valid=semantic!=null && (priority!="CRITICAL" || semantic==1)
        val first=if(valid) requireNotNull(semantic) else if(priority=="CRITICAL") 1 else 0
        val region=findings.firstOrNull()?.let {
            String.format(Locale.US,"%s at %.0f–%.0f%% across, %.0f–%.0f%% down. ",it.label,it.x1*100,it.x2*100,it.y1*100,it.y2*100)
        }.orEmpty()
        val source=if (valid) "Llama selection" else "Local rule fallback"
        return valid to "$source · $id · $priority\n$region${actions[first]} Next: ${actions[1-first]}"
    }
}


