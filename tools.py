import os


def read_file_tool(filename: str) -> str:
    with open(filename, "r") as f:
        return f.read()


def write_file_tool(filename: str, content: str) -> str:
    os.makedirs("reports", exist_ok=True)
    path = os.path.join("reports", filename)
    with open(path, "w") as f:
        f.write(content)
    return f"Report saved at {path}"
