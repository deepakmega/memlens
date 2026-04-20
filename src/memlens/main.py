from .cli import app

if __name__ == "__main__":
    banner = """\
╔═══════════════════════════════════════╗
║         memlens — MVP                 ║
║   Git-native memory manager          ║
╚═══════════════════════════════════════╝"""
    print(banner)
    app()

