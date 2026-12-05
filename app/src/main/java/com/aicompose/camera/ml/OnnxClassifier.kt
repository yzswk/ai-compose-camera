package com.aicompose.camera.ml

import android.content.Context
import android.graphics.Bitmap
import ai.onnxruntime.OnnxTensor
import ai.onnxruntime.OrtEnvironment
import ai.onnxruntime.OrtSession
import kotlinx.coroutines.Dispatchers
import kotlinx.coroutines.withContext
import kotlin.math.exp

/**
 * ONNX Runtime 主力模型推理 —— MobileNetV2 图像细分类（assets 内置，离线推理）。
 *
 * 2026-12-05 从 SqueezeNet 升级：
 * - Top-1 准确率 70.94% / Top-5 89.99%（SqueezeNet 约 58% / 80%）
 * - 补齐 ImageNet 均值/方差归一化（原实现只做 /255，精度打折）
 * - 输出改为 softmax 概率，confidence 不再是裸 logit
 * - session 进程级缓存，避免每次点「AI分析」重新加载 14MB 模型
 *
 * 模型：onnx/models mobilenetv2-7.onnx（opset 7，14.2MB，ImageNet-1k）
 */
class OnnxClassifier(private val context: Context) {

    private val env: OrtEnvironment = OrtEnvironment.getEnvironment()

    /** 进程内复用 session：ORT 环境是单例，session 线程安全 */
    private val session: OrtSession
        get() = synchronized(SESSION_LOCK) {
            cachedSession ?: run {
                val bytes = context.assets.open(MODEL_NAME).use { it.readBytes() }
                env.createSession(bytes).also { cachedSession = it }
            }
        }

    private val labels: List<String> by lazy {
        runCatching {
            context.assets.open("imagenet_labels.txt").bufferedReader().readLines()
        }.getOrElse { emptyList() }
    }

    data class Label(val index: Int, val name: String, val confidence: Float)

    /** 返回 top-k 细分类（confidence 为 softmax 概率 0..1） */
    suspend fun classify(bitmap: Bitmap, topK: Int = 5): List<Label> = withContext(Dispatchers.Default) {
        runCatching {
            val input = preprocess(bitmap)          // [1,3,224,224] float32
            val tensor = OnnxTensor.createTensor(env, input)
            val output = session.run(mapOf(session.inputNames.first() to tensor))
            // MobileNetV2 输出 [1,1000]；兼容旧的 [1,1000,1,1] / [1,1,1,1000]
            val scores = softmax(flattenScores(output.get(0).value))
            tensor.close(); output.close()
            topKIndices(scores, topK).map { (idx, conf) ->
                Label(idx, labelName(idx), conf)
            }
        }.getOrElse { emptyList() }
    }

    /** 递归展平任意维度的输出（Number / FloatArray / Array<*>） */
    private fun flattenScores(value: Any?): FloatArray {
        val out = mutableListOf<Float>()
        fun walk(v: Any?) {
            when (v) {
                is Number -> out.add(v.toFloat())
                is FloatArray -> v.forEach { out.add(it) }
                is Array<*> -> v.forEach { walk(it) }
            }
        }
        walk(value)
        return out.toFloatArray()
    }

    /** 数值稳定 softmax：max 平移避免 exp 溢出 */
    private fun softmax(scores: FloatArray): FloatArray {
        if (scores.isEmpty()) return scores
        val max = scores.maxOrNull() ?: 0f
        val exps = FloatArray(scores.size) { exp(scores[it] - max) }
        val sum = exps.sum()
        return FloatArray(scores.size) { if (sum > 0f) exps[it] / sum else 0f }
    }

    private fun topKIndices(scores: FloatArray, k: Int): List<Pair<Int, Float>> {
        return scores.withIndex()
            .sortedByDescending { it.value }
            .take(k.coerceAtMost(scores.size))
            .map { it.index to it.value }
    }

    private fun labelName(idx: Int): String {
        // ImageNetLabels.txt 第 0 行 background，1..1000 对应输出 0..999
        val i = idx + 1
        return if (labels.size > i) labels[i] else "class#$idx"
    }

    /** 224x224 RGB → [0,1] → ImageNet mean/std 归一化 → CHW */
    private fun preprocess(bitmap: Bitmap): Array<Array<Array<FloatArray>>> {
        val bmp = if (bitmap.width == 224 && bitmap.height == 224) bitmap
        else Bitmap.createScaledBitmap(bitmap, 224, 224, true)
        val pixels = IntArray(224 * 224)
        bmp.getPixels(pixels, 0, 224, 0, 0, 224, 224)
        if (bmp != bitmap) bmp.recycle()
        val chw = Array(3) { Array(224) { FloatArray(224) } }
        for (y in 0 until 224) {
            for (x in 0 until 224) {
                val p = pixels[y * 224 + x]
                val r = ((p shr 16) and 0xff) / 255f
                val g = ((p shr 8) and 0xff) / 255f
                val b = (p and 0xff) / 255f
                chw[0][y][x] = (r - MEAN_R) / STD_R
                chw[1][y][x] = (g - MEAN_G) / STD_G
                chw[2][y][x] = (b - MEAN_B) / STD_B
            }
        }
        return arrayOf(chw)
    }

    /** 细分类 → 构图建议（与 ML Kit 互补） */
    fun adviceFrom(labels: List<Label>): String? {
        val top = labels.maxByOrNull { it.confidence } ?: return null
        val n = top.name.lowercase()
        return when {
            n.contains("person") || n.contains("man") || n.contains("woman") ||
                    n.contains("baby") || n.contains("child") || n.contains("face") ->
                "MobileNet 识别为「${top.name}」：人物主体建议置于三分线，人眼位留出视线空间"
            n.contains("dog") || n.contains("cat") || n.contains("fox") || n.contains("bird") ||
                    n.contains("horse") || n.contains("animal") ->
                "MobileNet 识别为「${top.name}」：动物主体，在其视线/运动方向留白，连拍捕捉神态"
            n.contains("flower") || n.contains("plant") || n.contains("tree") ||
                    n.contains("forest") || n.contains("garden") ->
                "MobileNet 识别为「${top.name}」：低角度紧凑构图，虚化背景突出主体"
            n.contains("mountain") || n.contains("lake") || n.contains("sea") ||
                    n.contains("landscape") || n.contains("valley") ->
                "MobileNet 识别为「${top.name}」：风景场景，保持地平线水平，用前景物增强层次"
            n.contains("building") || n.contains("church") || n.contains("tower") ||
                    n.contains("palace") || n.contains("house") ->
                "MobileNet 识别为「${top.name}」：建筑主体，校正垂直线，可尝试对称构图"
            n.contains("food") || n.contains("pizza") || n.contains("cake") ||
                    n.contains("dish") || n.contains("fruit") ->
                "MobileNet 识别为「${top.name}」：美食建议 45° 俯拍，主体居中偏上，注意光线"
            n.contains("car") || n.contains("motor") || n.contains("bicycle") ||
                    n.contains("vehicle") ->
                "MobileNet 识别为「${top.name}」：交通工具，45° 前侧角度更富动感，留出前进方向空间"
            else -> "MobileNet 细分类：「${top.name}」（置信度 ${(top.confidence * 100).toInt()}%）"
        }
    }

    companion object {
        private const val MODEL_NAME = "mobilenetv2-7.onnx"
        private const val MEAN_R = 0.485f
        private const val MEAN_G = 0.456f
        private const val MEAN_B = 0.406f
        private const val STD_R = 0.229f
        private const val STD_G = 0.224f
        private const val STD_B = 0.225f

        private val SESSION_LOCK = Any()
        @Volatile
        private var cachedSession: OrtSession? = null
    }
}
