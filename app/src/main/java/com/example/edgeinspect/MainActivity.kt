package com.example.edgeinspect

import android.Manifest
import android.app.AlertDialog
import android.content.pm.PackageManager
import android.content.res.ColorStateList
import android.graphics.Bitmap
import android.graphics.BitmapFactory
import android.graphics.Color

import android.os.StatFs
import android.provider.OpenableColumns
import android.net.Uri
import android.os.Bundle
import android.os.SystemClock
import android.os.Build
import android.hardware.camera2.CameraCharacteristics
import androidx.camera.camera2.interop.Camera2CameraInfo
import android.view.View
import android.widget.AdapterView
import android.widget.ArrayAdapter
import android.widget.Button
import android.widget.ImageView
import android.widget.Spinner
import android.widget.TextView
import android.widget.Toast
import androidx.activity.result.contract.ActivityResultContracts
import androidx.appcompat.app.AppCompatActivity
import androidx.camera.core.CameraSelector
import androidx.camera.core.ImageAnalysis
import androidx.camera.core.ImageProxy
import androidx.camera.core.Preview
import androidx.camera.lifecycle.ProcessCameraProvider
import androidx.camera.view.PreviewView
import androidx.core.content.ContextCompat
import androidx.core.view.doOnLayout
import com.google.android.material.button.MaterialButton
import com.google.android.material.button.MaterialButtonToggleGroup
import java.io.File
import java.io.FileOutputStream
import java.security.MessageDigest
import java.nio.file.Files
import java.nio.file.StandardCopyOption
import java.text.SimpleDateFormat
import java.util.Date
import java.util.Locale
import java.util.concurrent.ExecutorService
import java.util.concurrent.Executors
import org.pytorch.executorch.extension.llm.LlmCallback
import org.pytorch.executorch.extension.llm.LlmGenerationConfig
import org.pytorch.executorch.extension.llm.LlmModule

class MainActivity : AppCompatActivity() {

    private data class Domain(
        val title: String,
        val sampleTitle: String,
        val assetName: String,
        val model: YoloModel? = null,
        val surfaceKey: String? = null,
        val referenceAsset: String? = null
    )

    private enum class Source { SAMPLE, UPLOAD, CAMERA }

    private val domains = listOf(
        Domain("PCB inspection", "PCB | Missing hole", "sample_missing_hole.jpg", model = YoloModel.PCB),
        Domain("Steel and metal", "Metal casting | Transfer example", "steel_metal_surface_crack.jpg", model = YoloModel.STEEL),
        Domain("Textile and fabric", "Textile | Oil stain and hole", "textile_fabric_oil_stain_hole.jpg", surfaceKey = "textile"),
        Domain("Packaging integrity", "Packaging | Seal breach and tear", "packaging_seal_breach_tear.jpg", surfaceKey = "packaging"),
        Domain("Automotive components", "Automotive | Casting porosity and crack", "automotive_casting_porosity_crack.jpg", surfaceKey = "automotive"),
        Domain("Pharmaceutical tablets", "Pharma | Chipped tablet and crack", "pharma_tablet_chipped_crack.jpg", surfaceKey = "pharma")
    )

    private val pcbSamples = listOf(
        Domain("PCB inspection", "PCB | Missing hole", "sample_missing_hole.jpg", model = YoloModel.PCB),
        Domain("PCB inspection", "PCB | Mouse bite", "sample_mouse_bite.jpg", model = YoloModel.PCB),
        Domain("PCB inspection", "PCB | Open circuit", "sample_open_circuit.jpg", model = YoloModel.PCB),
        Domain("PCB inspection", "PCB | Short", "sample_short.jpg", model = YoloModel.PCB),
        Domain("PCB inspection", "PCB | Spur", "sample_spur.jpg", model = YoloModel.PCB),
        Domain("PCB inspection", "PCB | Spurious copper", "sample_spurious_copper.jpg", model = YoloModel.PCB),
        Domain("PCB inspection", "Aligned PCB | Good reference control", "demo_pcb_good.jpg", YoloModel.PCB, referenceAsset = "demo_pcb_good.jpg"),
        Domain("PCB inspection", "Aligned PCB | Defective scan", "demo_pcb_defect.jpg", YoloModel.PCB, referenceAsset = "demo_pcb_good.jpg")
    )

    private val reviewSamples = mapOf(
        "textile" to listOf("Fabric · Hole" to "review_carpet_hole.jpg", "Mesh · Reference" to "review_grid_good.jpg"),
        "packaging" to listOf("Bottle · Damaged wall" to "review_bottle_broken_small.jpg", "Closure · Split teeth" to "review_zipper_split_teeth.jpg"),
        "automotive" to listOf("Fastener · Bent component" to "review_metal_nut_bent.jpg"),
        "pharma" to listOf("Tablet · Crack" to "review_pill_crack.jpg", "Capsule · Imprint" to "review_capsule_faulty_imprint.jpg")
    )

    private val currentDomain get() = domains[currentDomainIndex]
    private val engineTitle get() = currentModel?.title ?: "EfficientDet surface inspection"
    private val engine by lazy {
        val measuredDefault=if (Build.MODEL.equals("RMX3998",ignoreCase=true)) "GPU" else "CPU"
        val saved=getPreferences(MODE_PRIVATE).getString("engine",measuredDefault)
        val debug=applicationInfo.flags and android.content.pm.ApplicationInfo.FLAG_DEBUGGABLE != 0
        val requested=if (debug) intent.getStringExtra("engine") ?: saved else saved
        VisionEngine.entries.firstOrNull { it.name==requested } ?: VisionEngine.CPU
    }
    private var profile: InspectionProfile? = null
    @Volatile private var sensorRealtime=false
    private var detailedModel: YoloModel? = null
    private var detailDetector: YoloDetector? = null
    private var visibleCapture=0L
    private val surfaceDetector = lazy(LazyThreadSafetyMode.NONE) { SurfaceDetector(applicationContext,engine) }
    private val currentModel get() = domains[currentDomainIndex].model
    private val canInspectPhoto get() = currentDomain.surfaceKey != null || currentModel == YoloModel.STEEL || detectorReady
    // Only the serial inference executor initializes, uses and releases this session.
    private val steelDetector = lazy(LazyThreadSafetyMode.NONE) { YoloDetector(applicationContext, YoloModel.STEEL,engine=engine) }

    private val pcbTransfer = lazy(LazyThreadSafetyMode.NONE) {
        YoloDetector(applicationContext, YoloModel.PCB, detailed = true, engine = engine, transferPcb = true)
    }
    private lateinit var detector: YoloDetector
    private lateinit var overlayView: OverlayView
    private lateinit var tvMetrics: TextView
    private lateinit var tvRuntime: TextView
    private lateinit var tvResult: TextView
    private lateinit var tvResultDetail: TextView
    private lateinit var tvSeverity: TextView
    private lateinit var tvRecommendation: TextView
    private lateinit var tvAdvisorEngine: TextView
    private lateinit var tvCoverage: TextView
    private lateinit var tvLlamaStatus: TextView
    private lateinit var tvDomainStatus: TextView
    private lateinit var tvFooter: TextView
    private lateinit var tvImageName: TextView
    private lateinit var tvPreviewEmpty: TextView
    private lateinit var imagePreview: ImageView
    private lateinit var cameraPreview: PreviewView
    private lateinit var domainPicker: Spinner
    private lateinit var samplePicker: Spinner
    private lateinit var sourceToggle: MaterialButtonToggleGroup
    private lateinit var liveSourceButton: MaterialButton
    private lateinit var btnInspect: Button
    private lateinit var btnFreeze: Button
    private lateinit var btnChoosePhoto: Button
    private lateinit var btnViewLog: Button
    private lateinit var btnImportLlama: Button
    private lateinit var btnAskLlama: Button
    private lateinit var tvLlamaAdvice: TextView


    @Volatile private var inspectionRevision = 0L
    private lateinit var cameraExecutor: ExecutorService
    private lateinit var llamaExecutor: ExecutorService
    private val pharmaReviews by lazy { PharmaReviews(applicationContext) }
    private val power by lazy { getSystemService(android.os.PowerManager::class.java) }
    private var cadence=ThermalCadence()
    private var cadenceSession: Any?=null
    private var nextThermalRead=0L
    private var thermalStatus=0
    private var skippedFrames=0
    private val llamaAdvisor = ExecuTorchLlamaAdvisor()

    private var selectedBitmap: Bitmap? = null
    private var currentSource = Source.SAMPLE
    private var currentDomainIndex = 0
    private var domainInitialized = false
    private var currentSamples = pcbSamples
    private var lastAlertAt = 0L
    private var hasInspection = false
    @Volatile private var stationCalibration = 0L
    @Volatile private var stationCalibrated = false
    @Volatile private var smoothLive = true
    private var lastCameraFrame: Bitmap? = null
    private var currentImageName = "PCB | Missing hole"
    private var cameraSession: Any? = null
    private var cameraProvider: ProcessCameraProvider? = null
    @Volatile
    private var detectorReady = false
    @Volatile
    private var llamaReady = false
    @Volatile
    private var llamaBusy = false

    private val llamaModelFile: File
        get() = File(File(filesDir, "llama"), "Llama-3.2-1B-Instruct-QLORA_INT4_EO8.pte")
    private val llamaTokenizerFile: File
        get() = File(File(filesDir, "llama"), "tokenizer.model")

    @Volatile
    private var isFrozen = false
    private var lastFrozenDetections: List<Recognition> = emptyList()
    @Volatile
    private var lastInferenceTimeMs: Double = 0.0

    private val referenceBoard = lazy(LazyThreadSafetyMode.NONE) { ReferenceBoard(applicationContext) }
    private var referenceRevision: Long? = null
    private val referencePicker = registerForActivityResult(ActivityResultContracts.GetContent()) { uri ->
        if (uri != null && referenceRevision == inspectionRevision.toLong() && selectedBitmap != null &&
            currentSource == Source.UPLOAD && currentModel == YoloModel.PCB) inspectSelectedImage(referenceUri = uri)
        referenceRevision = null
    }

    private val imagePickerLauncher = registerForActivityResult(
        ActivityResultContracts.GetContent()
    ) { uri: Uri? ->
        if (uri != null) loadPickedImage(uri)
    }

    private val llamaFilesPicker = registerForActivityResult(
        ActivityResultContracts.OpenMultipleDocuments()
    ) { uris ->
        if (!uris.isNullOrEmpty()) importLlamaFiles(uris)
    }

    private val requestPermissionLauncher = registerForActivityResult(
        ActivityResultContracts.RequestPermission()
    ) { isGranted: Boolean ->
        if (isGranted && currentSource == Source.CAMERA) {
            startCamera()
        } else if (!isGranted && currentSource == Source.CAMERA) {
            Toast.makeText(this, "Camera permission is needed for live inspection.", Toast.LENGTH_LONG).show()
            sourceToggle.check(R.id.sourceSample)
        }
    }

    override fun onCreate(savedInstanceState: Bundle?) {
        super.onCreate(savedInstanceState)
        setContentView(R.layout.activity_main)
        val debug=applicationInfo.flags and android.content.pm.ApplicationInfo.FLAG_DEBUGGABLE != 0
        if ((debug && intent.getBooleanExtra("profile",false)) || getPreferences(MODE_PRIVATE).getBoolean("profile",false)) {
            profile=InspectionProfile(applicationContext)
            window.addFlags(android.view.WindowManager.LayoutParams.FLAG_KEEP_SCREEN_ON)
        }

        overlayView = findViewById(R.id.overlayView)
        tvMetrics = findViewById(R.id.tvMetrics)
        tvRuntime = findViewById(R.id.tvRuntime)
        tvResult = findViewById(R.id.tvResult)
        tvResultDetail = findViewById(R.id.tvResultDetail)
        tvSeverity = findViewById(R.id.tvSeverity)
        tvRecommendation = findViewById(R.id.tvRecommendation)
        tvAdvisorEngine = findViewById(R.id.tvAdvisorEngine)
        tvCoverage = findViewById(R.id.tvCoverage)
        tvLlamaStatus = findViewById(R.id.tvLlamaStatus)
        tvDomainStatus = findViewById(R.id.tvDomainStatus)
        tvFooter = findViewById(R.id.tvFooter)
        tvImageName = findViewById(R.id.tvImageName)
        tvPreviewEmpty = findViewById(R.id.tvPreviewEmpty)
        imagePreview = findViewById(R.id.imagePreview)
        cameraPreview = findViewById(R.id.cameraPreview)
        cameraPreview.scaleType = PreviewView.ScaleType.FIT_CENTER
        domainPicker = findViewById(R.id.domainPicker)
        samplePicker = findViewById(R.id.samplePicker)
        sourceToggle = findViewById(R.id.sourceToggle)
        liveSourceButton = findViewById(R.id.sourceCamera)
        btnInspect = findViewById(R.id.btnInspect)
        btnFreeze = findViewById(R.id.btnFreeze)
        btnChoosePhoto = findViewById(R.id.btnChoosePhoto)
        btnViewLog = findViewById(R.id.btnViewLog)
        btnImportLlama = findViewById(R.id.btnImportLlama)
        btnAskLlama = findViewById(R.id.btnAskLlama)
        tvLlamaAdvice = findViewById(R.id.tvLlamaAdvice)

        cameraExecutor = Executors.newSingleThreadExecutor()
        llamaExecutor = Executors.newSingleThreadExecutor()
        configureDomains()
        configureSamples()
        updateCoverageStatus()

        sourceToggle.addOnButtonCheckedListener { _, checkedId, isChecked ->
            if (isChecked) {
                when (checkedId) {
                    R.id.sourceSample -> showSource(Source.SAMPLE)
                    R.id.sourceUpload -> showSource(Source.UPLOAD)
                    R.id.sourceCamera -> showSource(Source.CAMERA)
                }
            }
        }

        findViewById<Button>(R.id.btnReference).setOnClickListener {
            if (selectedBitmap == null) Toast.makeText(this, "Choose the board to inspect first.", Toast.LENGTH_SHORT).show()
            else {
                referenceRevision = inspectionRevision.toLong()
                referencePicker.launch("image/*")
            }
        }
        btnChoosePhoto.setOnClickListener { imagePickerLauncher.launch("image/*") }
        btnInspect.setOnClickListener { inspectSelectedImage() }
        findViewById<Button>(R.id.btnDetailed).setOnClickListener { inspectSelectedImage(detailed = true) }
        findViewById<Button>(R.id.btnSetStation).setOnClickListener {
            stationCalibration++
            stationCalibrated = true
            resetResult("Measuring the empty station.")
        }
        findViewById<android.widget.CheckBox>(R.id.smoothLive).apply {
            isChecked = getPreferences(MODE_PRIVATE).getBoolean("smoothLive", true)
            smoothLive = isChecked
            setOnCheckedChangeListener { _, checked ->
                smoothLive = checked
                getPreferences(MODE_PRIVATE).edit().putBoolean("smoothLive", checked).apply()
                if (currentSource == Source.CAMERA && !isFrozen) {
                    btnFreeze.isEnabled = false
                    overlayView.setResults(emptyList())
                    resetResult("Waiting for the next analyzed frame.")
                }
            }
        }
        btnFreeze.setOnClickListener { toggleInspectionLock() }
        btnViewLog.setOnClickListener { showLocalLog() }
        findViewById<Button>(R.id.btnPharmaReviews).setOnClickListener { showPharmaReviews() }
        btnImportLlama.setOnClickListener {
            if (!llamaReady && llamaModelFile.exists() && llamaTokenizerFile.exists()) loadLlamaAdvisor()
            else llamaFilesPicker.launch(arrayOf("*/*"))
        }
        btnAskLlama.setOnClickListener { requestLlamaAdvice() }
        try {
            detector = YoloDetector(this,detailed=true,engine=engine,quantizedPcb=true)
            detectorReady = true
            tvRuntime.text = "VISION: " + detector.runtimeDescription + " | ON DEVICE"
        } catch (e: Exception) {
            tvRuntime.text = "VISION MODEL LOAD ERROR"
            tvResult.text = "The PCB model could not be loaded"
            tvResultDetail.text = e.localizedMessage ?: "Check the ONNX model asset."
            btnInspect.isEnabled = false
        }

        if(applicationInfo.flags and android.content.pm.ApplicationInfo.FLAG_DEBUGGABLE != 0 &&
            intent.getBooleanExtra("advisorTrial",false)) {
            llamaExecutor.execute {
                val out=File(filesDir,"advisor-trial.json")
                try {
                    val started = SystemClock.elapsedRealtimeNanos()
                    llamaAdvisor.load(llamaModelFile,llamaTokenizerFile)
                    File(filesDir,"advisor-load-ms.txt").writeText(((SystemClock.elapsedRealtimeNanos()-started)/1e6).toString())
                    llamaReady=true
                    AdvisorTrial.run(llamaAdvisor,out)
                } catch (e:Exception) { out.writeText(org.json.JSONObject().put("error",e.toString()).toString()) }
            }
        }
        if (applicationInfo.flags and android.content.pm.ApplicationInfo.FLAG_DEBUGGABLE != 0 &&
            intent.getBooleanExtra("acceleratorTrial", false)) {
            cameraExecutor.execute { AcceleratorTrial.run(applicationContext) { closing } }
        }
        if (applicationInfo.flags and android.content.pm.ApplicationInfo.FLAG_DEBUGGABLE != 0 &&
            intent.getBooleanExtra("pcbTrial", false)) {
            cameraExecutor.execute { runPcbTrial() }
        }
        if (applicationInfo.flags and android.content.pm.ApplicationInfo.FLAG_DEBUGGABLE != 0 &&
            intent.getBooleanExtra("stationTrial", false)) {
            cameraExecutor.execute {
                StationReplay.run(filesDir, { detectPart(it, domains.first()).first },
                    { board, ref -> referenceBoard.value.detect(board, ref) }, { closing })
            }
        }
        domainPicker.setSelection(0)
        sourceToggle.check(R.id.sourceSample)
        showSource(Source.SAMPLE)
        refreshLlamaUiState()
        val trial = listOf("advisorTrial","acceleratorTrial","pcbTrial","stationTrial","benchmark").any { intent.getBooleanExtra(it, false) }
        if (!trial && !llamaBusy && llamaModelFile.isFile && llamaTokenizerFile.isFile) {
            loadLlamaAdvisor(background = true)
        }
    }

    private fun runPcbTrial() {
        val result = org.json.JSONArray()
        val destination = File(filesDir, "pcb-trial.json")
        try {
            java.util.zip.ZipFile(File(filesDir, "pcb-fixtures.zip")).use { archive ->
                for (entry in archive.entries().asSequence().filter { it.name.endsWith(".jpg") && !it.name.startsWith("gold/") }) {
                    if (closing) return
                    val image = archive.getInputStream(entry).use { android.graphics.BitmapFactory.decodeStream(it) }
                    try {
                        val start = SystemClock.elapsedRealtimeNanos()
                        val (hits, actual) = if (entry.name.startsWith("paired/") || entry.name.startsWith("control/")) {
                            val other = archive.getEntry("gold/"+entry.name.substringAfter('/'))
                            val reference=archive.getInputStream(other).use { android.graphics.BitmapFactory.decodeStream(it) }
                            try { referenceBoard.value.detect(image,reference) to "Registered reference comparison · CPU" }
                            finally { reference.recycle() }
                        } else detectPart(image, domains.first())
                        result.put(org.json.JSONObject().put("image", entry.name).put("runtime", actual)
                            .put("ms", (SystemClock.elapsedRealtimeNanos()-start)/1e6)
                            .put("hits", org.json.JSONArray(hits.map {
                                listOf(it.confidence, it.classId, listOf(it.x1,it.y1,it.x2,it.y2))
                            })))
                    } catch (e: IllegalArgumentException) {
                        result.put(org.json.JSONObject().put("image", entry.name).put("review_required", e.message)
                            .put("hits", org.json.JSONArray()))
                    } finally { image.recycle() }
                }
            }
            destination.writeText(result.toString())
        } catch (error: Exception) {
            destination.writeText(org.json.JSONObject().put("error",error.toString()).toString())
        }
    }

    private fun configureDomains() {
        val adapter = ArrayAdapter(
            this,
            android.R.layout.simple_spinner_item,
            domains.map { it.title }
        )
        adapter.setDropDownViewResource(android.R.layout.simple_spinner_dropdown_item)
        domainPicker.adapter = adapter
        domainPicker.onItemSelectedListener = object : AdapterView.OnItemSelectedListener {
            override fun onItemSelected(parent: AdapterView<*>?, view: View?, position: Int, id: Long) {
                if (position !in domains.indices || (domainInitialized && position == currentDomainIndex && currentSamples.isNotEmpty())) return
                domainInitialized = true
                currentDomainIndex = position
                findViewById<Button>(R.id.btnPharmaReviews).visibility=if(currentDomain.surfaceKey=="pharma") View.VISIBLE else View.GONE
                val selected = currentDomain
                cameraExecutor.execute {
                    // Move session setup off the first frame. Detection retries on initialization failure.
                    runCatching {
                        if (selected.model == YoloModel.STEEL) steelDetector.value
                        else if (selected.surfaceKey != null) surfaceDetector.value
                        Unit
                    }.onFailure { android.util.Log.w("EdgeInspect", "Model preparation failed", it) }
                }
                currentSamples = if (position == 0) pcbSamples else {
                    val examples = reviewSamples[currentDomain.surfaceKey].orEmpty().map { (title, file) ->
                        currentDomain.copy(sampleTitle = title, assetName = file)
                    }
                    examples + currentDomain
                }
                configureSampleItems()
                liveSourceButton.isEnabled = canInspectPhoto
                tvDomainStatus.text = when (currentModel) {
                    YoloModel.STEEL -> "YOLOv8n · Hot-rolled steel strip"
                    YoloModel.PCB -> "PCB YOLO model | Camera, photos and samples"
                    null -> "EfficientDet · Typed defects and surface anomalies"
                }
                tvDomainStatus.setTextColor(
                    ContextCompat.getColor(
                        this@MainActivity,
                        if (canInspectPhoto) R.color.brand_green else R.color.status_amber
                    )
                )
                overlayView.setResults(emptyList())
                selectedBitmap = null
                if (currentSource == Source.CAMERA) {
                    stopCamera()
                    showSource(Source.CAMERA)
                } else if (currentSource == Source.SAMPLE) {
                    loadSample(0)
                } else if (currentSource == Source.UPLOAD) {
                    btnChoosePhoto.isEnabled = true
                    selectedBitmap = null
                    imagePreview.setImageDrawable(null)
                    tvImageName.text = "No photo selected"
                    tvPreviewEmpty.text = "Choose an inspection photo to preview it here."
                    tvPreviewEmpty.visibility = View.VISIBLE
                    btnInspect.isEnabled = false
                    resetResult(if (canInspectPhoto) "Choose a photo to inspect." else "Photo preview only. No detector installed for this domain.")
                }
            }

            override fun onNothingSelected(parent: AdapterView<*>?) = Unit
        }
    }

    private fun configureSamples() {
        configureSampleItems()
        samplePicker.onItemSelectedListener = object : AdapterView.OnItemSelectedListener {
            override fun onItemSelected(parent: AdapterView<*>?, view: View?, position: Int, id: Long) {
                if (currentSource == Source.SAMPLE && position in currentSamples.indices) {
                    loadSample(position)
                }
            }

            override fun onNothingSelected(parent: AdapterView<*>?) = Unit
        }
    }

    private fun configureSampleItems() {
        val adapter = ArrayAdapter(
            this,
            android.R.layout.simple_spinner_item,
            currentSamples.map { it.sampleTitle }
        )
        adapter.setDropDownViewResource(android.R.layout.simple_spinner_dropdown_item)
        samplePicker.adapter = adapter
    }

    private fun updateCoverageStatus() {
        val performance=findViewById<Button>(R.id.btnPerformance)
        performance.text="Vision engine · ${engine.title}"
        performance.setOnClickListener {
            val prefs=getPreferences(MODE_PRIVATE)
            val items=arrayOf("Use FP32 CPU","Use Arm XNNPACK","Try Android NNAPI","Use GPU for boards and steel","Turn profiling ${if (profile==null) "on" else "off"}","Benchmark vision engines")
            AlertDialog.Builder(this).setTitle("Performance settings").setItems(items) { _,index ->
                if (index==5) { startEngineBenchmark(); return@setItems }
                if (index<4) prefs.edit().putString("engine", VisionEngine.entries[index].name).apply()
                else prefs.edit().putBoolean("profile", profile==null).apply()
                intent.removeExtra("engine")
                intent.removeExtra("profile")
                recreate()
            }.show()
        }
        if (applicationInfo.flags and android.content.pm.ApplicationInfo.FLAG_DEBUGGABLE != 0 && intent.getBooleanExtra("benchmark",false)) {
            intent.removeExtra("benchmark")
            performance.post { startEngineBenchmark() }
        }
        tvCoverage.text = "YOLO inspects boards and rolled steel. EfficientDet screens fabric, packaging, components and tablets or capsules. Review all findings on the part."
        findViewById<Button>(R.id.btnModelSettings).setOnClickListener {
            val panel = findViewById<View>(R.id.modelPanel)
            val expand = panel.visibility != View.VISIBLE
            panel.visibility = if (expand) View.VISIBLE else View.GONE
            (it as Button).text = if (expand) "Hide model settings" else "On-device model settings"
        }
    }

    @Volatile private var closing=false
    private var benchmarking=false
    private fun startEngineBenchmark() {
        if(benchmarking) return
        if(currentSource==Source.CAMERA) sourceToggle.check(R.id.sourceSample)
        benchmarking=true
        tvMetrics.text="Benchmarking vision providers on bundled parts…"
        cameraExecutor.execute {
            try {
                VisionBenchmark.run(applicationContext) { closing }
                runOnUiThread { if(!closing) tvMetrics.text="Benchmark saved · vision-benchmark.json" }
            } finally { runOnUiThread { benchmarking=false } }
        }
    }

    private fun refreshLlamaUiState() {
        val filesAvailable = llamaModelFile.exists() && llamaTokenizerFile.exists()
        tvLlamaStatus.text = when {
            llamaReady -> "Llama 3.2 1B · ExecuTorch ready"
            filesAvailable -> "Built with Llama | Official files imported; tap Load to initialize"
            else -> "Llama 3.2 + ExecuTorch | Import the official .pte model and tokenizer"
        }
        tvLlamaStatus.setTextColor(
            ContextCompat.getColor(this, if (llamaReady) R.color.brand_green else R.color.status_amber)
        )
        btnImportLlama.text = when {
            llamaBusy -> "Llama advisor busy..."
            llamaReady -> "Replace Llama model files"
            filesAvailable -> "Load Llama advisor"
            else -> "Import Llama 3.2 model + tokenizer"
        }
        btnImportLlama.isEnabled = !llamaBusy
        btnAskLlama.isEnabled = filesAvailable && !llamaBusy
    }

    private fun importLlamaFiles(uris: List<Uri>) {
        val namedUris = uris.map { it to (queryDisplayName(it) ?: "") }
        val modelUri = namedUris.firstOrNull { it.second.endsWith(".pte", ignoreCase = true) }?.first
        val tokenizerUri = namedUris.firstOrNull { it.second.equals("tokenizer.model", ignoreCase = true) }?.first
        if (modelUri == null || tokenizerUri == null) {
            Toast.makeText(this, "Select the official .pte model and tokenizer.model together.", Toast.LENGTH_LONG).show()
            return
        }

        llamaBusy = true
        refreshLlamaUiState()
        llamaExecutor.execute {
            try {
                llamaReady = false
                llamaAdvisor.close()
                val modelDir = File(filesDir, "llama")
                if (!modelDir.exists() && !modelDir.mkdirs()) {
                    throw IllegalStateException("Could not create app storage for the model.")
                }
                if (StatFs(filesDir.absolutePath).availableBytes < 1_250_000_000L) {
                    throw IllegalStateException("At least 1.25 GB of free phone storage is needed to import the model safely.")
                }

                val modelPart = File(modelDir, "model.pte.part")
                val tokenizerPart = File(modelDir, "tokenizer.model.part")
                val modelSha = copyUriToFile(modelUri, modelPart)
                val expectedSha = "ab7b7ebf97421c7770ad97d4abfdf8650a7d9f9dc1ce9a0c4663d49f7b7a08ac"
                if (!modelSha.equals(expectedSha, ignoreCase = true)) {
                    modelPart.delete()
                    throw IllegalArgumentException("The .pte checksum does not match the official ExecuTorch Community release.")
                }
                val tokenizerSha = copyUriToFile(tokenizerUri, tokenizerPart)
                val expectedTokenizerSha = "82e9d31979e92ab929cd544440f129d9ecd797b69e327f80f17e1c50d5551b55"
                if (!tokenizerSha.equals(expectedTokenizerSha, ignoreCase = true)) {
                    tokenizerPart.delete()
                    throw IllegalArgumentException("The tokenizer checksum does not match the official release.")
                }
                replaceFileAtomically(modelPart, llamaModelFile)
                replaceFileAtomically(tokenizerPart, llamaTokenizerFile)

                runOnUiThread {
                    llamaBusy = false
                    refreshLlamaUiState()
                    Toast.makeText(this, "Official Llama files imported. Tap Load Llama advisor.", Toast.LENGTH_LONG).show()
                }
            } catch (error: Throwable) {
                File(filesDir, "llama/model.pte.part").delete()
                File(filesDir, "llama/tokenizer.model.part").delete()
                runOnUiThread {
                    llamaBusy = false
                    refreshLlamaUiState()
                    tvLlamaStatus.text = "Llama import failed: " + (error.localizedMessage ?: error.javaClass.simpleName)
                    Toast.makeText(this, "Could not import the Llama model.", Toast.LENGTH_LONG).show()
                }
            }
        }
    }

    private fun queryDisplayName(uri: Uri): String? {
        contentResolver.query(uri, arrayOf(OpenableColumns.DISPLAY_NAME), null, null, null)?.use { cursor ->
            if (cursor.moveToFirst()) {
                val index = cursor.getColumnIndex(OpenableColumns.DISPLAY_NAME)
                if (index >= 0) return cursor.getString(index)
            }
        }
        return uri.lastPathSegment
    }

    private fun copyUriToFile(uri: Uri, target: File): String {
        val digest = MessageDigest.getInstance("SHA-256")
        val input = contentResolver.openInputStream(uri)
            ?: throw IllegalArgumentException("Could not read the selected file.")
        input.use { source ->
            FileOutputStream(target).use { output ->
                val buffer = ByteArray(1024 * 1024)
                while (true) {
                    val count = source.read(buffer)
                    if (count < 0) break
                    digest.update(buffer, 0, count)
                    output.write(buffer, 0, count)
                }
                output.fd.sync()
            }
        }
        return digest.digest().joinToString("") { byte ->
            (byte.toInt() and 0xff).toString(16).padStart(2, '0')
        }
    }

    private fun replaceFileAtomically(source: File, destination: File) {
        try {
            Files.move(
                source.toPath(),
                destination.toPath(),
                StandardCopyOption.REPLACE_EXISTING,
                StandardCopyOption.ATOMIC_MOVE
            )
        } catch (_: Exception) {
            if (destination.exists() && !destination.delete()) {
                throw IllegalStateException("Could not replace the existing Llama file.")
            }
            if (!source.renameTo(destination)) {
                throw IllegalStateException("Could not save the imported Llama file.")
            }
        }
    }

    private fun loadLlamaAdvisor(adviceRevision: Long? = null, background: Boolean = false) {
        if (!llamaModelFile.exists() || !llamaTokenizerFile.exists()) {
            llamaFilesPicker.launch(arrayOf("*/*"))
            return
        }
        llamaBusy = true
        refreshLlamaUiState()
        tvLlamaStatus.text = "Loading Llama 3.2 on the phone. This can take time and memory..."
        llamaExecutor.execute {
            try {
                llamaAdvisor.load(llamaModelFile, llamaTokenizerFile)
                llamaReady = true
                runOnUiThread {
                    llamaBusy = false
                    refreshLlamaUiState()
                    if (!background && !closing) Toast.makeText(this, "Llama advisor loaded locally.", Toast.LENGTH_LONG).show()
                    if (adviceRevision != null && isCurrentInspection(adviceRevision)) requestLlamaAdvice()
                }
            } catch (error: Throwable) {
                llamaReady = false
                runOnUiThread {
                    llamaBusy = false
                    refreshLlamaUiState()
                    tvLlamaStatus.text =
                        "Llama runtime could not load this PTE: " + (error.localizedMessage ?: error.javaClass.simpleName)
                }
            }
        }
    }

    private fun isCurrentInspection(revision: Long): Boolean =
        revision == inspectionRevision && !isFinishing && !isDestroyed

    private fun invalidateInspection() {
        inspectionRevision++
        findViewById<Button>(R.id.btnDetailed).visibility = View.GONE
        hasInspection = false
        lastCameraFrame = null
        lastFrozenDetections = emptyList()
        lastInferenceTimeMs = 0.0
    }

    private fun requestLlamaAdvice() {
        if (!hasInspection || (currentSource == Source.CAMERA && !isFrozen)) return
        val revision = inspectionRevision
        if (llamaBusy) return
        if (!llamaReady) {
            tvLlamaAdvice.visibility = View.VISIBLE
            tvLlamaAdvice.text = "Loading the on-device advisor..."
            loadLlamaAdvisor(revision)
            return
        }
        val severityOrder=mapOf("CRITICAL" to 3,"MAJOR" to 2,"MINOR" to 1)
        val detections = lastFrozenDetections.sortedWith(compareByDescending<Recognition> {
            severityOrder[inspectionAdvice(listOf(it)).first] ?: 0
        }.thenByDescending { it.confidence })
        val priority=if (detections.isEmpty()) "NONE DETECTED" else inspectionAdvice(detections).first
        val sop=InspectionSop.retrieve(currentDomain.surfaceKey ?: currentDomain.model!!.name,detections.firstOrNull()?.label)
        val reversed=kotlin.random.Random.nextBoolean()
        val prompt=sop.prompt(detections,priority,reversed)

        llamaBusy = true
        btnAskLlama.isEnabled = false
        tvLlamaAdvice.text = "Generating local advisory..."
        tvLlamaAdvice.visibility = View.VISIBLE
        tvAdvisorEngine.text = "Advisory source: ExecuTorch Llama 3.2 | human review required"
        llamaExecutor.execute {
            try {
                llamaAdvisor.generatePair(
                    prompt, sop.prompt(detections, priority, !reversed), sop,
                    maxNewTokens = 3,
                    onComplete = { response,ttft,elapsed,callbacks,stats ->
                        val (accepted,text)=sop.selectedAction(response,detections,priority)
                        profile?.event("advisor","sop" to sop.id,"priority" to priority,
                            "reversed" to reversed,"raw_choice" to response,"accepted" to accepted,"ttft_ms" to ttft,
                            "total_ms" to elapsed,"callbacks" to callbacks,"native_stats" to stats)
                        runOnUiThread {
                            llamaBusy = false
                            if (!isCurrentInspection(revision)) {
                                if (!isDestroyed && !isFinishing) refreshLlamaUiState()
                                return@runOnUiThread
                            }
                            tvLlamaAdvice.text = text
                            refreshLlamaUiState()
                        }
                    },
                    onError = { message ->
                        runOnUiThread {
                            llamaBusy = false
                            if (!isCurrentInspection(revision)) {
                                if (!isDestroyed && !isFinishing) refreshLlamaUiState()
                                return@runOnUiThread
                            }
                            tvLlamaAdvice.text = "Llama generation failed: " + message
                            refreshLlamaUiState()
                        }
                    }
                )
            } catch (error: Throwable) {
                runOnUiThread {
                    llamaBusy = false
                            if (!isCurrentInspection(revision)) {
                                if (!isDestroyed && !isFinishing) refreshLlamaUiState()
                                return@runOnUiThread
                            }
                    tvLlamaAdvice.text =
                        "Llama generation failed: " + (error.localizedMessage ?: error.javaClass.simpleName)
                    refreshLlamaUiState()
                }
            }
        }
    }

    private fun showSource(source: Source) {
        if (currentSource == Source.CAMERA && source != Source.CAMERA) stopCamera()
        currentSource = source
        isFrozen = false
        overlayView.setResults(emptyList())
        btnAskLlama.visibility = View.GONE
        tvLlamaAdvice.visibility = View.GONE
        btnFreeze.text = "Freeze and lock inspection"
        btnFreeze.backgroundTintList = ColorStateList.valueOf(Color.rgb(18, 145, 105))

        samplePicker.visibility = if (source == Source.SAMPLE) View.VISIBLE else View.GONE
        findViewById<Button>(R.id.btnReference).visibility =
            if (source == Source.UPLOAD && currentModel == YoloModel.PCB) View.VISIBLE else View.GONE
        btnChoosePhoto.visibility = if (source == Source.UPLOAD) View.VISIBLE else View.GONE
        btnInspect.visibility = if (source == Source.CAMERA) View.GONE else View.VISIBLE
        findViewById<Button>(R.id.btnSetStation).visibility = if (source == Source.CAMERA) View.VISIBLE else View.GONE
        btnFreeze.visibility = if (source == Source.CAMERA) View.VISIBLE else View.GONE
        findViewById<View>(R.id.smoothLive).apply {
            visibility = btnFreeze.visibility
            isEnabled = true
        }
        imagePreview.visibility = if (source == Source.CAMERA) View.GONE else View.VISIBLE
        cameraPreview.visibility = if (source == Source.CAMERA) View.VISIBLE else View.GONE

        when (source) {
            Source.SAMPLE -> loadSample(samplePicker.selectedItemPosition.coerceAtLeast(0))
            Source.UPLOAD -> {
                btnChoosePhoto.isEnabled = true
                selectedBitmap = null
                imagePreview.setImageDrawable(null)
                tvImageName.text = "No photo selected"
                tvPreviewEmpty.text = "Choose an inspection photo to preview it here."
                tvPreviewEmpty.visibility = View.VISIBLE
                btnInspect.isEnabled = false
                resetResult(if (canInspectPhoto) {
                    "Choose a photo, then run the selected on-device model."
                } else {
                    "Choose a photo to preview. This domain has no trained/validated Android model in this build."
                })
            }
            Source.CAMERA -> {
                if (!canInspectPhoto) {
                    Toast.makeText(this, "The detector is unavailable for this area.", Toast.LENGTH_LONG).show()
                    sourceToggle.check(R.id.sourceSample)
                    return
                }
                currentImageName = "Live camera | ${currentDomain.title}"
                tvImageName.text = currentImageName
                tvPreviewEmpty.text = "Starting live camera..."
                tvPreviewEmpty.visibility = View.VISIBLE
                resetResult("Point the camera at the part. Freeze a frame to review and log it.")
                startCameraIfAllowed()
            }
        }
    }

    private fun loadSample(position: Int) {
        if (currentSamples.isEmpty()) return
        val index = position.coerceIn(currentSamples.indices)
        val sample = currentSamples[index]
        currentImageName = sample.sampleTitle
        try {
            val bitmap = assets.open("samples/" + sample.assetName).use {
                BitmapFactory.decodeStream(it)
            } ?: throw IllegalStateException("The sample image could not be decoded.")
            selectedBitmap = bitmap
            imagePreview.setImageBitmap(bitmap)
            imagePreview.visibility = View.VISIBLE
            tvPreviewEmpty.visibility = View.GONE
            tvImageName.text = sample.sampleTitle
            val enabled = canInspectPhoto
            btnInspect.isEnabled = enabled
            overlayView.setResults(emptyList())
            resetResult(if (enabled) {
                if (sample.referenceAsset == null) "Sample loaded. Run the $engineTitle detector to review candidates."
                else "Aligned binary scan 50600050. Run inspection to compare with its bundled known-good reference."
            } else {
                "Reference image only. No trained/validated model for this domain is packaged; inference is disabled."
            })
        } catch (e: Exception) {
            selectedBitmap = null
            tvPreviewEmpty.text = "Could not load this sample image."
            tvPreviewEmpty.visibility = View.VISIBLE
            resetResult(e.localizedMessage ?: "Sample asset missing.")
            btnInspect.isEnabled = false
        }
    }

    private fun loadPickedImage(uri: Uri) {
        if (currentSource != Source.UPLOAD) return
        selectedBitmap = null
        imagePreview.setImageDrawable(null)
        overlayView.setResults(emptyList())
        btnInspect.isEnabled = false
        resetResult("Loading the selected photo.")
        val revision = inspectionRevision
        tvPreviewEmpty.text = "Loading photo..."
        tvPreviewEmpty.visibility = View.VISIBLE
        btnChoosePhoto.isEnabled = false
        cameraExecutor.execute {
            val bitmap = try {
                decodePickedBitmap(uri)
            } catch (_: Exception) {
                null
            }
            runOnUiThread {
                if (!isCurrentInspection(revision) || currentSource != Source.UPLOAD) return@runOnUiThread
                btnChoosePhoto.isEnabled = true
                if (bitmap == null) {
                    selectedBitmap = null
                    tvPreviewEmpty.text = "Could not open that photo. Choose a JPEG or PNG image."
                    tvPreviewEmpty.visibility = View.VISIBLE
                    btnInspect.isEnabled = false
                    return@runOnUiThread
                }
                selectedBitmap = bitmap
                currentImageName = "Uploaded photo | " + domains[currentDomainIndex].title
                imagePreview.setImageBitmap(bitmap)
                tvPreviewEmpty.visibility = View.GONE
                tvImageName.text = currentImageName
                val enabled = canInspectPhoto
                btnInspect.isEnabled = enabled
                overlayView.setResults(emptyList())
                resetResult(if (enabled) {
                    "Photo loaded. Run the $engineTitle detector to review candidates."
                } else {
                    "Photo preview only. This domain has no trained/validated Android model in this build."
                })
            }
        }
    }

    private fun decodePickedBitmap(uri: Uri) = decodeInspectionImage(contentResolver, uri)

    private fun startCameraIfAllowed() {
        if (ContextCompat.checkSelfPermission(this, Manifest.permission.CAMERA) == PackageManager.PERMISSION_GRANTED) {
            startCamera()
        } else {
            requestPermissionLauncher.launch(Manifest.permission.CAMERA)
        }
    }

    private fun startCamera() {
        if (currentSource != Source.CAMERA || !canInspectPhoto) return
        val domain = currentDomain
        val session = Any()
        stationCalibrated = false
        findViewById<Button>(R.id.btnSetStation).isEnabled = true
        btnFreeze.isEnabled = false
        val gate = LivePartGate()
        var appliedCalibration = -1L
        var previousRevision = -1L
        var previousFrameMs = -1L
        cameraSession = session
        val cameraProviderFuture = ProcessCameraProvider.getInstance(this)
        cameraProviderFuture.addListener({
            try {
                val provider = cameraProviderFuture.get()
                if (cameraSession !== session || isDestroyed || isFinishing) return@addListener
                cameraProvider = provider
                val preview = Preview.Builder().build().also {
                    it.setSurfaceProvider(cameraPreview.surfaceProvider)
                }
                val imageAnalyzer = ImageAnalysis.Builder()
                    .setBackpressureStrategy(ImageAnalysis.STRATEGY_KEEP_ONLY_LATEST)
                    .setOutputImageFormat(ImageAnalysis.OUTPUT_IMAGE_FORMAT_RGBA_8888)
                    .build()
                    .also {
                        it.setAnalyzer(cameraExecutor) { imageProxy ->
                            processImageProxy(imageProxy, session, domain, gate) { frame, calibration, revision ->
                                if (appliedCalibration != calibration) {
                                    gate.calibrate(frame)
                                    appliedCalibration = calibration
                                }
                                val now = SystemClock.elapsedRealtime()
                                if (previousRevision != revision || now - previousFrameMs > 3500L) gate.resetTracks()
                                previousFrameMs = now
                                previousRevision = revision
                            }
                        }
                    }
                provider.unbindAll()
                if (cameraPreview.viewPort == null) {
                    cameraPreview.doOnLayout {
                        if (cameraSession === session) startCamera()
                    }
                    return@addListener
                }
                val viewPort = requireNotNull(cameraPreview.viewPort)
                val group = androidx.camera.core.UseCaseGroup.Builder().setViewPort(viewPort)
                    .addUseCase(preview).addUseCase(imageAnalyzer).build()
                val camera = provider.bindToLifecycle(this, CameraSelector.DEFAULT_BACK_CAMERA, group)
                sensorRealtime=Camera2CameraInfo.from(camera.cameraInfo).getCameraCharacteristic(CameraCharacteristics.SENSOR_INFO_TIMESTAMP_SOURCE)==CameraCharacteristics.SENSOR_INFO_TIMESTAMP_SOURCE_REALTIME
                tvPreviewEmpty.visibility = View.GONE
            } catch (e: Exception) {
                tvPreviewEmpty.text = "Could not start the camera."
                tvPreviewEmpty.visibility = View.VISIBLE
                tvResultDetail.text = e.localizedMessage ?: "Check camera permission and try again."
            }
        }, ContextCompat.getMainExecutor(this))
    }

    private fun stopCamera() {
        cameraSession = null
        cameraProvider?.unbindAll()
        cameraProvider = null
    }

    private fun processImageProxy(imageProxy: ImageProxy, session: Any, domain: Domain, gate: LivePartGate,
                                  prepare: (IntArray, Long, Long) -> Unit) {
        val arrival=SystemClock.elapsedRealtimeNanos()
        val capture=imageProxy.imageInfo.timestamp
        val revision = inspectionRevision
        if (isFrozen) {
            imageProxy.close()
            return
        }
        try {
            val now=arrival/1000000L
            if(cadenceSession!==session) {
                cadenceSession=session; cadence=ThermalCadence(); nextThermalRead=0; skippedFrames=0
            }
            if(now>=nextThermalRead) {
                thermalStatus=if(Build.VERSION.SDK_INT>=29) power.currentThermalStatus else 0
                nextThermalRead=now+1000
            }
            if(!cadence.accept(now,thermalStatus)) { skippedFrames++; return }
            val dropped=skippedFrames
            skippedFrames=0
            val interval=cadence.intervalMs
            val bitmap = imageProxy.toBitmap()
            val degrees = imageProxy.imageInfo.rotationDegrees
            val rotated = orientedFrame(bitmap, imageProxy.cropRect, degrees)
            if (rotated !== bitmap) bitmap.recycle()
            val start = System.nanoTime()
            val cells = stationGrid(rotated)
            val calibrated = stationCalibrated
            if (calibrated) prepare(cells, stationCalibration, revision.toLong())
            val present = calibrated && gate.hasPart(cells)
            val (raw, runtime) = if (present) detectPart(rotated, domain) else emptyList<Recognition>() to "Station monitor"
            val detections = if (present) gate.confirmed(raw, smoothLive) else emptyList()
            val provisional = gate.provisional()
            val pending = raw.isNotEmpty() && detections.isEmpty()
            val elapsed = (System.nanoTime() - start) / 1_000_000.0
            runOnUiThread {
                if (cameraSession === session && isCurrentInspection(revision) && !isFrozen) {
                    if (!present || pending) {
                        hasInspection = false
                        lastCameraFrame = null
                        lastFrozenDetections = emptyList()
                        overlayView.setResults(emptyList(), rotated.width, rotated.height, provisional)
                        tvResult.text = if (!present) "Waiting for part" else "Checking candidate"
                        tvResult.setTextColor(Color.rgb(25, 92, 92))
                        tvResultDetail.text = when {
                            !calibrated -> "Clear the station and tap Set empty station."
                            !present -> "Place a part in view. Keep camera and lighting fixed."
                            provisional.isEmpty() -> "Candidates lie outside the changed station area. Reposition the part or inspect a still."
                            else -> "Waiting for a consistent location and label across three analyzed frames."
                        }
                        tvSeverity.text = "Review priority pending"
                        tvRecommendation.text = ""
                        tvMetrics.text = runtime
                        btnFreeze.isEnabled = false
                        return@runOnUiThread
                    }
                    btnFreeze.isEnabled = true
                    lastCameraFrame = rotated
                    visibleCapture=if(sensorRealtime && capture in 1..arrival) capture else 0L
                    showDetections(detections, elapsed, runtime, rotated.width, rotated.height)
                    if (provisional.isNotEmpty()) overlayView.setResults(detections, rotated.width, rotated.height, provisional)
                    if(interval>0) tvMetrics.append(" · Thermal pacing ${interval} ms")
                    if (profile!=null && Build.VERSION.SDK_INT>=29 && overlayView.isHardwareAccelerated) {
                        visibleCapture=capture
                        val comparable=sensorRealtime && capture in 1..arrival
                        overlayView.viewTreeObserver.registerFrameCommitCallback {
                            if (visibleCapture==capture && cameraSession===session) {
                                val committed=SystemClock.elapsedRealtimeNanos()
                                profile?.event("frame","domain" to domain.title,"engine" to runtime,
                                    "thermal_interval_ms" to interval,"skipped_since_frame" to dropped,"capture_ns" to capture,"candidates" to detections.size,"detector_ms" to elapsed,
                                    "arrival_to_commit_ms" to (committed-arrival)/1e6,
                                    "capture_to_commit_ms" to if(comparable) (committed-capture)/1e6 else null)
                            }
                        }
                    }
                }
            }
        } catch (e: Exception) {
            gate.resetTracks()
            runOnUiThread {
                if (cameraSession !== session || !isCurrentInspection(revision) || isFrozen) return@runOnUiThread
                resetResult("Could not analyze this camera frame.")
                overlayView.setResults(emptyList())
                tvResult.text = if (e is InsufficientSurfaceDetail) "Reframe the part" else "Inspection error"
                hasInspection = false
                lastFrozenDetections = emptyList()
                lastCameraFrame = null
                btnFreeze.isEnabled = false
                tvResultDetail.text = e.localizedMessage ?: "Could not analyze this camera frame."
            }
        } finally {
            imageProxy.close()
        }
    }

    private fun inspectSelectedImage(detailed: Boolean = false, referenceUri: Uri? = null) {
        val domain = currentDomain
        val referenceAsset = if (currentSource == Source.SAMPLE)
            currentSamples.getOrNull(samplePicker.selectedItemPosition)?.referenceAsset else null
        if (!canInspectPhoto) {
            Toast.makeText(this, "The ONNX model is not ready.", Toast.LENGTH_LONG).show()
            return
        }
        val bitmap = selectedBitmap
        if (bitmap == null) {
            Toast.makeText(this, "Choose or load an image first.", Toast.LENGTH_SHORT).show()
            return
        }

        resetResult("Running locally on the phone.")
        overlayView.setResults(emptyList())
        val revision = inspectionRevision
        btnInspect.isEnabled = false
        tvResult.text = "Inspecting image..."
        tvMetrics.text = engineTitle + " · Inspecting"
        cameraExecutor.execute {
            try {
                val start = System.nanoTime()
                val (detections, runtime) = if (referenceUri != null || referenceAsset != null) {
                    val knownGood = (if (referenceUri != null) decodePickedBitmap(referenceUri)
                        else assets.open("samples/$referenceAsset").use { BitmapFactory.decodeStream(it) })
                        ?: error("Reference image could not be decoded.")
                    try { referenceBoard.value.detect(bitmap, knownGood) to "Registered reference comparison · CPU" }
                    finally { knownGood.recycle() }
                } else detectPart(bitmap, domain, detailed)
                val elapsed = (System.nanoTime() - start) / 1_000_000.0
                runOnUiThread {
                    if (!isCurrentInspection(revision)) return@runOnUiThread
                    btnInspect.isEnabled = selectedBitmap != null && canInspectPhoto
                    showDetections(detections, elapsed, runtime, bitmap.width, bitmap.height)
                    appendInspectionLog(if (referenceUri != null || referenceAsset != null) "$currentImageName · paired reference" else currentImageName)
                }
            } catch (e: Exception) {
                runOnUiThread {
                    if (!isCurrentInspection(revision)) return@runOnUiThread
                    btnInspect.isEnabled = selectedBitmap != null && canInspectPhoto
                    tvResult.text = if (e is InsufficientSurfaceDetail) "Reframe the part" else "Inspection error"
                    tvMetrics.text = engineTitle + " · Unassessed"
                    tvResultDetail.text = e.localizedMessage ?: "Could not analyze this image."
                }
            }
        }
    }

    private fun detectPart(bitmap: Bitmap, domain: Domain, detailed: Boolean = false): Pair<List<Recognition>, String> {
        domain.surfaceKey?.let { return surfaceDetector.value.detect(bitmap, it) to surfaceDetector.value.runtimeDescription }
        val active = if (domain.model == YoloModel.STEEL) steelDetector.value else detector
        val first = if (detailed && domain.model != YoloModel.PCB) emptyList() else active.detect(bitmap, .45f, .45f)
        val fast = if (domain.model == YoloModel.PCB) {
            active.applyNms(first + pcbTransfer.value.detect(bitmap, .45f, .45f), .45f)
        } else first
        if (!detailed && fast.any { it.confidence>=.75f }) return fast to if (domain.model == YoloModel.PCB) "PCB dual pass · ${active.runtimeDescription} / ${pcbTransfer.value.runtimeDescription}" else active.runtimeDescription
        if (detailedModel!=domain.model || detailDetector==null) {
            detailDetector?.close()
            detailDetector=null
            detailDetector=YoloDetector(applicationContext,requireNotNull(domain.model),true,engine)
            detailedModel=domain.model
        }
        val detail=requireNotNull(detailDetector)
        val alreadyFullFp32 = domain.model == YoloModel.PCB && (engine == VisionEngine.GPU || engine == VisionEngine.NNAPI)
        val merged = (if (alreadyFullFp32) fast else fast + detail.detect(bitmap, .45f, .45f)).toMutableList()
        if ((detailed && domain.model == YoloModel.PCB) || merged.none { it.confidence >= .75f }) {
            // Overlapping quadrants cover the full part, including defects across a tile seam.
            val w=(bitmap.width*.62).toInt().coerceAtLeast(1)
            val h=(bitmap.height*.62).toInt().coerceAtLeast(1)
            for (y in listOf(0,bitmap.height-h).distinct()) for (x in listOf(0,bitmap.width-w).distinct()) {
                val crop=Bitmap.createBitmap(bitmap,x,y,w,h)
                try {
                    merged+=detail.detect(crop,.45f,.45f).map {
                        it.copy(x1=(x+it.x1*w)/bitmap.width,x2=(x+it.x2*w)/bitmap.width,
                                y1=(y+it.y1*h)/bitmap.height,y2=(y+it.y2*h)/bitmap.height)
                    }
                } finally { if (crop!==bitmap) crop.recycle() }
            }
        }
        return detail.applyNms(merged,.45f) to (if (detailed) "Detailed verification · " else "Verification · ") + detail.runtimeDescription
    }

    private fun showDetections(detections: List<Recognition>, inferenceTime: Double, runtime: String, width: Int, height: Int) {
        findViewById<Button>(R.id.btnDetailed).visibility =
            if (currentSource != Source.CAMERA && currentModel != null && !runtime.startsWith("Detailed verification") && !runtime.startsWith("Registered reference")) View.VISIBLE else View.GONE
        hasInspection = true
        lastFrozenDetections = detections
        lastInferenceTimeMs = inferenceTime
        overlayView.setResults(detections, width, height)
        btnAskLlama.visibility = if (currentSource != Source.CAMERA || isFrozen) View.VISIBLE else View.GONE
        tvRuntime.text = "$engineTitle · On device"
        tvMetrics.text = runtime + " | " + String.format(Locale.US, "%.0f ms per frame", inferenceTime)

        if (detections.isEmpty()) {
            tvResult.text = "No defect candidate detected"
            tvResult.setTextColor(Color.rgb(132, 91, 18))
            tvResultDetail.text = "No $engineTitle candidates at the current thresholds. This does not prove the part is defect-free; human review is required."
            tvSeverity.text = "Candidate severity: none detected"
            tvSeverity.setTextColor(Color.rgb(132, 91, 18))
            tvRecommendation.text = "Recommendation: verify image focus and lighting, then complete the normal manual QC check."
        } else {
            val summary = detections.groupBy { it.label }.entries.joinToString(", ") { entry ->
                entry.key.replace('_', ' ') + " (" + entry.value.size + ")"
            }
            val (severity, advice) = inspectionAdvice(detections)
            tvResult.text = if (detections.size == 1) "Defect candidate detected" else "Defect candidates detected"
            tvResult.setTextColor(Color.rgb(183, 63, 43))
            tvResultDetail.text = summary + ". Model detections are candidates; confirm against the inspection procedure."
            tvSeverity.text = "Review priority · $severity"
            val now = android.os.SystemClock.elapsedRealtime()
            if (severity in setOf("CRITICAL","MAJOR") && (currentSource != Source.CAMERA || now - lastAlertAt > 10000L)) {
                lastAlertAt = now
                tvSeverity.performHapticFeedback(android.view.HapticFeedbackConstants.LONG_PRESS)
                tvSeverity.announceForAccessibility("$severity review. $advice")
                if (currentSource==Source.CAMERA && visibleCapture>0 && sensorRealtime) {
                    profile?.event("alert","priority" to severity,"capture_to_dispatch_ms" to
                        (SystemClock.elapsedRealtimeNanos()-visibleCapture)/1e6)
                }
            }
            tvSeverity.setTextColor(
                Color.rgb(
                    if (severity == "CRITICAL") 183 else if (severity == "MAJOR") 181 else 132,
                    if (severity == "CRITICAL") 63 else if (severity == "MAJOR") 111 else 91,
                    if (severity == "CRITICAL") 43 else if (severity == "MAJOR") 20 else 18
                )
            )
            tvRecommendation.text = "Recommendation: $advice"
        }
        tvAdvisorEngine.text = if (llamaReady) "Local inspection rules · Llama advisor ready" else "Local inspection rules"
        tvFooter.text = if(currentDomain.surfaceKey=="pharma") "Assistive triage · Human sign-off required for every tablet or capsule." else "AI output is advisory. Human review is required; this is not a compliance decision."
    }

    private fun inspectionAdvice(detections: List<Recognition>): Pair<String, String> {
        if (currentModel == YoloModel.PCB) return classifyPcbCandidates(detections)
        val labels = detections.map { it.label }.toSet()
        val urgent = setOf("surface crack", "crack", "foreign material", "contamination", "broken wall", "puncture", "appearance mismatch")
        val priority = when {
            labels.any { it in urgent } -> "CRITICAL"
            labels.any { it !in setOf("unclassified surface anomaly", "whole-image appearance review") } -> "MAJOR"
            else -> "REVIEW"
        }
        val action = when (currentDomain.surfaceKey) {
            "textile" -> "Mark the fabric location. Inspect the weave under even light and compare with the approved swatch."
            "packaging" -> "Set the item aside. Verify the closure and barrier using the approved integrity check."
            "automotive" -> "Hold the component for inspection. Verify the marked region against the drawing and prescribed crack check."
            "pharma" -> "Segregate the suspect unit for quality review. Verify its surface and imprint against the batch reference."
            else -> "Inspect the indicated steel surface under controlled light and compare with the part specification."
        }
        return priority to action
    }

    private fun classifyPcbCandidates(detections: List<Recognition>): Pair<String, String> {
        val labels = detections.map { it.label.lowercase(Locale.US) }.toSet()
        return when {
            labels.any { it.contains("missing_hole") || it == "short" || it.contains("open_circuit") } ->
                "CRITICAL" to "Hold this PCB for operator review; inspect the indicated region and follow the approved rework or rejection procedure."
            labels.any { it.contains("spurious_copper") || it.contains("mouse_bite") || it == "pin hole" } ->
                "MAJOR" to "Route to quality review; verify the copper/edge feature under the plant inspection standard before disposition."
            labels.any { it.contains("spur") } ->
                "MINOR" to "Mark the candidate for routine QC confirmation and compare with the product drawing and acceptance limits."
            else ->
                "UNASSESSED" to "Escalate the candidate to a qualified inspector; this class has no configured severity rule."
        }
    }

    private fun resetResult(detail: String) {
        invalidateInspection()
        tvResult.text = "Ready to inspect"
        tvResult.setTextColor(Color.rgb(31, 41, 55))
        tvResultDetail.text = detail
        tvSeverity.text = "Candidate severity: unassessed"
        tvSeverity.setTextColor(Color.rgb(132, 91, 18))
        tvRecommendation.text = "Recommendations are advisory and require an operator's review."
        tvLlamaAdvice.visibility = View.GONE
        btnAskLlama.visibility = View.GONE
        tvAdvisorEngine.text = "Local inspection rules"
        tvRuntime.text = "$engineTitle · On device"
        tvMetrics.text = "$engineTitle · Ready"
        tvFooter.text = if(currentDomain.surfaceKey=="pharma") "Assistive triage · Human sign-off required for every tablet or capsule." else "AI output is advisory. Human review is required; this is not a compliance decision."
    }

    private fun toggleInspectionLock() {
        if (!isFrozen && !hasInspection) {
            Toast.makeText(this, "Waiting for the first inspected frame.", Toast.LENGTH_SHORT).show()
            return
        }
        isFrozen = !isFrozen
        findViewById<Button>(R.id.btnSetStation).isEnabled = !isFrozen
        findViewById<View>(R.id.smoothLive).isEnabled = !isFrozen
        if (isFrozen) {
            imagePreview.setImageBitmap(lastCameraFrame)
            lastCameraFrame?.let { overlayView.setResults(lastFrozenDetections, it.width, it.height) }
            cameraPreview.visibility = View.INVISIBLE
            imagePreview.visibility = View.VISIBLE
            btnFreeze.text = "Resume live camera"
            btnFreeze.backgroundTintList = ColorStateList.valueOf(Color.rgb(18, 145, 105))
            tvFooter.text = "INSPECTION LOCKED | Human review required; not a compliance decision."
            btnAskLlama.visibility = View.VISIBLE
            appendInspectionLog()
        } else {
            resetResult("Waiting for the next camera frame.")
            imagePreview.setImageDrawable(null)
            imagePreview.visibility = View.GONE
            cameraPreview.visibility = View.VISIBLE
            overlayView.setResults(emptyList())
            btnFreeze.text = "Freeze and lock inspection"
            tvFooter.text = if(currentDomain.surfaceKey=="pharma") "Assistive triage · Human sign-off required for every tablet or capsule." else "AI output is advisory. Human review is required; this is not a compliance decision."
            btnAskLlama.visibility = View.GONE
            tvLlamaAdvice.visibility = View.GONE
        }
    }

    private fun appendInspectionLog(logSource: String = currentImageName) {
        val writeStart=SystemClock.elapsedRealtimeNanos()
        val detections = lastFrozenDetections
        val result = if (detections.isEmpty()) "NO_CANDIDATE_REVIEW_REQUIRED" else "CANDIDATES_REVIEW_REQUIRED"
        val classes = detections.groupBy { it.label }
            .toSortedMap()
            .map { entry -> entry.key + ":" + entry.value.size }
            .joinToString("|")
        val severity = if (detections.isEmpty()) "NONE_DETECTED" else inspectionAdvice(detections).first
        val advice = if (detections.isEmpty()) {
            "Manual QC check required"
        } else {
            inspectionAdvice(detections).second
        }
        val logFile = File(filesDir, "inspection_log_v2.csv")
        val writeHeader = !logFile.exists() || logFile.length() == 0L
        try {
            val reviewId=if(currentDomain.surfaceKey=="pharma") java.util.UUID.randomUUID().toString() else null
            if(reviewId!=null) pharmaReviews.pending(reviewId,currentImageName,if(classes.isEmpty()) "No visible candidate" else classes)
            logFile.appendText(buildString {
                if (writeHeader) appendLine("timestamp,domain,source,result,defect_count,classes,severity,recommendation,latency_ms,human_review_required")
                appendLine(
                    listOf(
                        csvCell(SimpleDateFormat("yyyy-MM-dd'T'HH:mm:ssXXX", Locale.US).format(Date())),
                        csvCell(domains[currentDomainIndex].title),
                        csvCell(logSource),
                        csvCell(result),
                        detections.size.toString(),
                        csvCell(classes),
                        csvCell(severity),
                        csvCell(if(reviewId==null) advice else "$advice · Triage record $reviewId"),
                        String.format(Locale.US, "%.1f", lastInferenceTimeMs),
                        "true"
                    ).joinToString(",")
                )
            })
            profile?.event("csv","domain" to currentDomain.title,"write_ms" to (SystemClock.elapsedRealtimeNanos()-writeStart)/1e6)
            Toast.makeText(this, "Inspection saved locally.", Toast.LENGTH_SHORT).show()
            if (!llamaBusy && !llamaReady && llamaModelFile.isFile && llamaTokenizerFile.isFile) loadLlamaAdvisor(background = true)
        } catch (_: Exception) {
            Toast.makeText(this, "Could not save the inspection log.", Toast.LENGTH_LONG).show()
        }
    }

    private fun showPharmaReviews() {
        val rows=pharmaReviews.entries()
        if(rows.isEmpty()) { Toast.makeText(this,"No pharmaceutical inspections recorded yet.",Toast.LENGTH_SHORT).show(); return }
        AlertDialog.Builder(this).setTitle("Pharma triage sign-off").setItems(rows.map{it.description}.toTypedArray()) { _,i ->
            val entry=rows[i]
            if(entry.description.startsWith("Pending sign-off")) {
                val name=android.widget.EditText(this).apply { hint="Reviewer name" }
                var disposition="Checked against reference"
                val dialog=AlertDialog.Builder(this).setTitle("Record human review")
                    .setSingleChoiceItems(arrayOf("Checked against reference","Hold for investigation"),0) { _,n ->
                        disposition=if(n==0) "Checked against reference" else "Hold for investigation"
                    }.setView(name).setNegativeButton("Cancel",null).setPositiveButton("Sign",null).create()
                dialog.setOnShowListener {
                    dialog.getButton(AlertDialog.BUTTON_POSITIVE).setOnClickListener {
                        if(name.text.isBlank()) name.error="Enter the reviewer's name"
                        else {
                            pharmaReviews.sign(entry.id,name.text.toString(),disposition)
                            dialog.dismiss(); showPharmaReviews()
                        }
                    }
                }
                dialog.show()
            }
        }.setNegativeButton("Close",null).show()
    }

    private fun csvCell(value: String): String = "\"" + value.replace("\"", "\"\"") + "\""

    private fun showLocalLog() {
        val logFile = File(filesDir, "inspection_log_v2.csv")
        val rows = if (logFile.exists()) logFile.readLines().drop(1).takeLast(20).asReversed() else emptyList()
        val message = if (rows.isEmpty()) {
            "No inspections have been logged on this phone yet."
        } else {
            rows.joinToString("\n\n") { row -> row.replace(",", "  |  ").replace("\"", "") }
        }
        AlertDialog.Builder(this)
            .setTitle("Local inspection log")
            .setMessage(message)
            .setPositiveButton("Close", null)
            .show()
    }

    override fun onDestroy() {
        closing=true
        inspectionRevision++
        stopCamera()
        profile?.close()
        cameraExecutor.execute {
            detailDetector?.close()
            if (referenceBoard.isInitialized()) referenceBoard.value.close()
            if (pcbTransfer.isInitialized()) pcbTransfer.value.close()
            if (detectorReady) detector.close()
            if (steelDetector.isInitialized()) steelDetector.value.close()
            if (surfaceDetector.isInitialized()) surfaceDetector.value.close()
        }
        cameraExecutor.shutdown()
        llamaExecutor.execute { llamaAdvisor.close() }
        llamaExecutor.shutdown()
        pharmaReviews.close()
        super.onDestroy()
    }
}



/** ExecuTorch LLM operations are invoked on the dedicated advisor executor. */
class ExecuTorchLlamaAdvisor {
    @Volatile
    private var module: LlmModule? = null

    fun load(modelFile: File, tokenizerFile: File) {
        close()
        val candidate = LlmModule(modelFile.absolutePath, tokenizerFile.absolutePath, 0f)
        try {
            candidate.load()
            module = candidate
        } catch (error: Throwable) {
            candidate.close()
            throw error
        }
    }

    fun generatePair(
        prompt: String, swappedPrompt: String, sop: InspectionSop, maxNewTokens: Int,
        onComplete: (String,Double?,Double,Int,String) -> Unit, onError: (String) -> Unit
    ) {
        data class Result(val raw:String,val first:Double?,val total:Double,val count:Int,val stats:String)
        fun pass(text: String): Result? {
            var result: Result? = null
            var failure: String? = null
            generate(text, maxNewTokens, { raw,first,total,count,stats ->
                result = Result(raw,first,total,count,stats)
            }, { failure = it })
            if (result == null || failure != null) {
                onError(failure ?: "Advisor returned no result.")
                return null
            }
            return result
        }
        val first = pass(prompt) ?: return
        val second = pass(swappedPrompt) ?: return
        val trace = org.json.JSONObject().put("first_response", first.raw)
            .put("swapped_response", second.raw).put("first_native", first.stats)
            .put("swapped_native", second.stats).toString()
        onComplete(sop.agreedChoice(first.raw,second.raw),first.first,first.total + second.total,
            first.count + second.count,trace)
    }

    fun generate(
        prompt: String,
        maxNewTokens: Int,
        onComplete: (String,Double?,Double,Int,String) -> Unit,
        onError: (String) -> Unit
    ) {
        val activeModule = module ?: throw IllegalStateException("Load the Llama advisor first.")
        val response = StringBuilder()
        var generatedTokenCount = 0
        val generationConfig = LlmGenerationConfig.create()
            // ExecuTorch Android 1.5.1 maps seqLen to native token capacity; its
            // maxNewTokens field is not passed through by this overload.
            .seqLen(256)
            .maxNewTokens(maxNewTokens)
            .temperature(0f)
            .echo(false)
            .warming(false)
            .build()
        activeModule.resetContext()
        val started=SystemClock.elapsedRealtimeNanos()
        var first:Long?=null
        activeModule.generate(prompt, generationConfig, object : LlmCallback {
            override fun onResult(result: String) {
                if (first==null && result.isNotEmpty()) first=SystemClock.elapsedRealtimeNanos()
                if (generatedTokenCount < maxNewTokens) {
                    response.append(result)
                    generatedTokenCount += 1
                    val decision = response.toString().trim()
                    if (decision.trimEnd('.', ')', ':').uppercase(Locale.US) in setOf("YES","NO") || generatedTokenCount >= maxNewTokens) activeModule.stop()
                }
            }

            override fun onStats(stats: String) {
                onComplete(response.toString().trim(),first?.let { (it-started)/1e6 },
                    (SystemClock.elapsedRealtimeNanos()-started)/1e6,generatedTokenCount,stats)
            }

            override fun onError(errorCode: Int, message: String) {
                onError("ExecuTorch error " + errorCode + ": " + message)
            }
        })
    }

    private fun normalizeAdvice(text: String): String {
        val cleaned = text
            .replace(Regex("<\\|[^|]+\\|>"), "")
            .replace("**", "")
            .trim()
        val uniqueSentences = cleaned
            .split(Regex("(?<=[.!?])\\s+"))
            .map { it.trim() }
            .filter { it.isNotEmpty() }
            .distinctBy { it.lowercase(Locale.US) }
        return uniqueSentences.joinToString(" ").split(Regex("\\s+"))
            .take(50)
            .joinToString(" ")
    }

    fun close() {
        val previous = module
        module = null
        previous?.close()
    }
}





