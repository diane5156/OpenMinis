package com.openminis.app.provider.antigravity

import android.content.Context
import com.openminis.app.data.model.LLMModel
import com.openminis.app.provider.MinisUserAgent
import com.openminis.app.provider.ModelsDevApi
import com.openminis.app.provider.ProviderModelsCache
import kotlinx.coroutines.Dispatchers
import kotlinx.coroutines.withContext
import okhttp3.OkHttpClient
import okhttp3.Request
import org.json.JSONArray
import org.json.JSONObject

/**
 * Antigravity models API — mirrors iOS `AntigravityModelsAPI`.
 *
 * Queries the user's self-hosted `agy-acp-bridge` (`GET <baseURL>/acp/models`),
 * which runs `agy models` on the host and returns the live model catalog.
 */
object AntigravityModelsApi {
    private val client = OkHttpClient()
    private val cache = ProviderModelsCache("antigravity")

    suspend fun fetchModels(
        accessToken: String,
        baseURL: String,
        context: Context? = null,
        forceRefresh: Boolean = false,
        netTag: String? = null,
    ): List<LLMModel> = withContext(Dispatchers.IO) {
        val trimmedBase = baseURL.trim().trimEnd('/')
        if (trimmedBase.isEmpty()) return@withContext emptyList()

        val cacheKey = "$trimmedBase|$accessToken"
        if (context != null && !forceRefresh) {
            cache.load(context, cacheKey)?.let { return@withContext it }
        }

        val path = if (forceRefresh) "acp/models?refresh=1" else "acp/models"
        val reqBuilder = Request.Builder()
            .url("$trimmedBase/$path")
            .get()
            .header("User-Agent", MinisUserAgent.DEFAULT)
            .header("Accept", "application/json")
        val trimmedToken = accessToken.trim()
        if (trimmedToken.isNotEmpty()) {
            reqBuilder.header("Authorization", "Bearer $trimmedToken")
        }

        val response = try {
            com.openminis.app.network.NetworkHttp.client(netTag, client).newCall(reqBuilder.build()).execute()
        } catch (_: Exception) {
            return@withContext emptyList()
        }

        val body = response.use { it.body?.string() } ?: return@withContext emptyList()
        if (!response.isSuccessful) {
            if (context != null && (response.code == 401 || response.code == 403)) {
                cache.invalidate(context, cacheKey)
            }
            return@withContext emptyList()
        }

        val models = try {
            parseModels(JSONObject(body))
        } catch (_: Exception) {
            return@withContext emptyList()
        }

        if (models.isEmpty()) return@withContext emptyList()
        val enriched = ModelsDevApi.enrichModels(models)
        if (context != null) cache.save(context, cacheKey, enriched)
        enriched
    }

    private fun parseModels(json: JSONObject): List<LLMModel> {
        val modelsField = json.opt("models") ?: return emptyList()
        val out = mutableListOf<LLMModel>()

        when (modelsField) {
            is JSONObject -> {
                val keys = modelsField.keys()
                while (keys.hasNext()) {
                    val id = keys.next()
                    val meta = modelsField.optJSONObject(id)
                    val displayName = meta?.optString("displayName", id) ?: id
                    out.add(
                        LLMModel(
                            id = id,
                            displayName = displayName,
                            provider = "Antigravity",
                            supportsReasoning = true,
                            inputModalities = listOf("text", "image"),
                        ),
                    )
                }
            }
            is JSONArray -> {
                for (i in 0 until modelsField.length()) {
                    val obj = modelsField.optJSONObject(i) ?: continue
                    val id = obj.optString("id").ifEmpty { obj.optString("name") }
                    if (id.isEmpty()) continue
                    val displayName = obj.optString("displayName", id)
                    out.add(
                        LLMModel(
                            id = id,
                            displayName = displayName,
                            provider = "Antigravity",
                            supportsReasoning = true,
                            inputModalities = listOf("text", "image"),
                        ),
                    )
                }
            }
        }
        return out
    }
}
