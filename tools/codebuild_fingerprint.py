"""独立复现 agent_web._code_build() 的指纹算法，用于核对 A1/A2 源码指纹。
只读，不导入应用代码，不需要 flask 等 Web 依赖。
用法: python _codebuild_fingerprint.py <源码根目录>
"""
import hashlib
import os
import sys

RELS = (
    "engine/analytics.py", "engine/geo.py", "data/geo_network.json",
    "data/la_map_snapshot.json", "static/maps.html", "resources/catalog.json", "resources/topic_vectors.npz",
    "tools/codebuild_fingerprint.py", "engine/adapters.py", "engine/forecast.py",
    "engine/visualizations/__init__.py", "engine/visualizations/schema.py",
    "engine/visualizations/weekly.py","engine/visualizations/forecast.py","engine/visualizations/roads.py",
    "static/vendor/html-to-image-1.11.13.js","static/viz/mount.js","static/viz/chart.css","static/viz/weekly.js","static/viz/roads.js","static/viz/forecast.js",
    "engine/window_comparison.py", "engine/road_delivery.py", "engine/sample_evidence.py", "engine/paragraphs.py", "engine/evidence_scope.py",
    "agent_web.py", "engine/agent.py",
    "engine/intent_planner.py", "engine/unified_graph.py", "engine/query_scope.py", "engine/action_plan.py",
    "engine/dashboard_data.py", "engine/day_constraints.py",
    "map_query.py", "condition_parser.py",
    "wsgi_app.py",
    "static/index.html", "static/dashboard.html", "static/site.css",
    "static/site-header.html", "static/data.html", "static/la_real_map.js",
    "static/vendor/i18next-27.2.17.min.js", "static/vendor/i18next-browser-languagedetector-8.3.2.min.js",
    "static/la_demo.html", "data/dashboard_stats.json",
    "data/la_observed_speed_w1.json", "data/catalog.json",
    "data/dashboard_daily.json",
    "static/threads.js", "engine/tools.py",
    "engine/session_state.py", "engine/intent_decision.py", "engine/task_control.py", "engine/control.py", "engine/road_request.py", "engine/view_goal.py",
    "engine/road_priority.py", "engine/road_draft.py", "engine/turn_explanation.py", "engine/turn_effects.py",
    "engine/session_store.py", "engine/upload_service.py", "engine/auxiliary.py", "engine/tool_contract.py",
    "engine/llm_client.py", "engine/knowledge.py", "engine/measures.py",
    "engine/road_search.py", "engine/hourly_speed.py", "engine/map_daily.py", "engine/evidence.py",
    "static/vendor/maplibre-gl.js", "static/vendor/maplibre-gl.css",
    "static/vendor/chart.umd.js", "engine/observations.py",
    "engine/direct_queries.py", "engine/i18n_answer.py", "engine/road_flow.py",
    "engine/speed_metrics.py", "engine/result_tools.py", "engine/dialogue.py", "engine/task_graph.py", "resources/cities.txt", "engine/weekly_diagnosis.py", "engine/road_decision.py", "engine/road_state.py", "engine/road_answer.py", "engine/knowledge_graph.py", "engine/diagnostic_advice.py", "engine/turn_plan.py", "engine/turn_state.py", "engine/turns.py", "engine/verified_query.py", "engine/turn_view.py", "engine/reply_state.py", "engine/conversation.py",
    "engine/grounded.py", "engine/retrieval.py", "engine/traffic_notes.py",
    "resources/forecast_207.npz", "data/topic_vectors.npz", "requirements.txt",
    "i18n_vi.json", "data/evidence.sqlite", "data/metr_la_tsl/nearest_roads.json",
)


def code_build(base):
    h = hashlib.md5()
    missing = []
    for rel in RELS:
        p = os.path.join(base, rel)
        if os.path.isfile(p):
            with open(p, "rb") as stream:
                for chunk in iter(lambda: stream.read(131072), b""):
                    h.update(chunk)
        else:
            missing.append(rel)
    return h.hexdigest()[:12], missing


if __name__ == "__main__":
    root = sys.argv[1]
    fp, missing = code_build(root)
    print("code_build =", fp)
    print("files_hashed =", len(RELS) - len(missing), "/", len(RELS))
    if missing:
        print("missing =", missing)
