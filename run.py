"""One-click launcher for Mini Text LLM Studio."""
import uvicorn

if __name__ == "__main__":
    print("====================================================")
    print("  Mini Text LLM Studio (Pure Text PyTorch Edition)")
    print("  Open in browser: http://127.0.0.1:8000")
    print("====================================================")
    uvicorn.run("backend.server:app", host="127.0.0.1", port=8000, reload=False)
