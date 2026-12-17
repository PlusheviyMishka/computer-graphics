import ctypes
import os
import pathlib
import re
import subprocess


root = pathlib.Path(__file__).resolve().parents[1]
build = root / "build"
work = build / "qa"
work.mkdir(exist_ok=True)


def arguments(command):
    argc = ctypes.c_int()
    parse = ctypes.windll.shell32.CommandLineToArgvW
    parse.argtypes = [ctypes.c_wchar_p, ctypes.POINTER(ctypes.c_int)]
    parse.restype = ctypes.POINTER(ctypes.c_wchar_p)
    pointer = parse(command, ctypes.byref(argc))
    result = [pointer[i] for i in range(argc.value)]
    ctypes.windll.kernel32.LocalFree(pointer)
    return result


commands = subprocess.check_output(["ninja", "-t", "commands", "vulkan-starter-app.exe"],
                                   cwd=build, text=True).splitlines()
compile_command = next(command for command in commands if command.endswith("-c " + root.as_posix() + "/source/main.cpp"))
compile_args = arguments(compile_command)
for flag in ("-MT", "-MF"):
    index = compile_args.index(flag)
    del compile_args[index:index+2]
compile_args.remove("-MD")
compile_args[compile_args.index("-o")+1] = str(work / "test_lab4.obj")
compile_args[compile_args.index("-c")+1] = str(root / "tests" / "test_lab4.cpp")
print("Compiling actual application.cpp inside the isolated harness", flush=True)
subprocess.run(compile_args, cwd=build, check=True, timeout=60)

link_command = next(command for command in reversed(commands) if " -o vulkan-starter-app.exe " in command)
link_command = link_command.split("&& ", 1)[1].split(" &&", 1)[0]
link_args = arguments(link_command)
link_args = [arg for arg in link_args if arg != "-mwindows" and
             not arg.endswith("/source/application.cpp.obj") and
             not arg.startswith("-Wl,--out-implib")]
index = next(i for i, arg in enumerate(link_args) if arg.endswith("/source/main.cpp.obj"))
link_args[index] = str(work / "test_lab4.obj")
link_args[link_args.index("-o")+1] = str(work / "test_lab4.exe")
print("Linking with current graphics and ImGui objects", flush=True)
subprocess.run(link_args, cwd=build, check=True, timeout=60)

environment = os.environ.copy()
environment["PATH"] = str(pathlib.Path(compile_args[0]).parent) + os.pathsep + environment.get("PATH", "")
environment.pop("VK_INSTANCE_LAYERS", None)
environment["VK_LAYER_ENABLES"] = "VK_VALIDATION_FEATURE_ENABLE_SYNCHRONIZATION_VALIDATION_EXT"
result = subprocess.run([str(work / "test_lab4.exe")], cwd=build, env=environment,
                        capture_output=True, text=True, timeout=60)
(work / "test_lab4.stdout.log").write_text(result.stdout, encoding="utf-8")
(work / "test_lab4.stderr.log").write_text(result.stderr, encoding="utf-8")
print(result.stdout)
if result.stderr:
    print(result.stderr)
assert result.returncode == 0, f"harness exit code {result.returncode}"
assert not re.search(r"VUID-|Validation Error|Validation Warning|\[(?:ERROR|WARNING)(?::|\])", result.stdout+result.stderr), "vulkan validation diagnostics"
assert "ALL CPU AND GPU SCENARIOS PASSED" in result.stdout
print("PASS: process exited normally; no Vulkan validation warnings or errors")

