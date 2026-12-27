# -*- coding: utf-8 -*-
"""
为「PDF 自动裁边」注册 Windows 资源管理器右键菜单（仅当前用户，HKCU，无需管理员）。

用两个平级菜单项，不用层叠子菜单：Win11 的「显示更多选项」里层叠项常常展不开、
点了也没反应，平级项点击行为最确定。

用法：
    python register_menu.py install     安装右键菜单
    python register_menu.py uninstall   卸载右键菜单
    python register_menu.py status      查看当前状态
"""

import os
import subprocess
import sys
import winreg

APP_DIR = os.path.dirname(os.path.abspath(__file__))
SCRIPT = os.path.join(APP_DIR, "pdf_crop_tool.py")

SHELL_BASE = r"Software\Classes\SystemFileAssociations\.pdf\shell"
# 旧版本用过层叠菜单，卸载时要一并清掉
LEGACY_KEY = SHELL_BASE + r"\PdfAutoCrop"
GUI_KEY = SHELL_BASE + r"\PdfAutoCropGui"
QUICK_KEY = SHELL_BASE + r"\PdfAutoCropQuick"


def find_pythonw():
    """优先用与本脚本相同的解释器目录下的 pythonw.exe，避免缺少 Tcl/Tk 的运行时。"""
    exe_dir = os.path.dirname(sys.executable)
    candidate = os.path.join(exe_dir, "pythonw.exe")
    if os.path.isfile(candidate):
        return candidate
    # 回落到本机已装好的 Python 3.12
    fallback = os.path.expandvars(
        r"%LOCALAPPDATA%\Programs\Python\Python312\pythonw.exe")
    if os.path.isfile(fallback):
        return fallback
    raise FileNotFoundError("未找到 pythonw.exe，无法注册右键菜单。")


def _set_value(key, name, value):
    winreg.SetValueEx(key, name, 0, winreg.REG_SZ, value)


def _del_value(key, name):
    try:
        winreg.DeleteValue(key, name)
    except FileNotFoundError:
        pass


def _write_verb(path, label, cmdline):
    """写一个普通菜单项（直接带 command，不层叠）。"""
    with winreg.CreateKey(winreg.HKEY_CURRENT_USER, path) as k:
        _set_value(k, None, label)
        _set_value(k, "MUIVerb", label)
        # 清掉旧的图标引用与层叠标记，避免残留影响展开/点击
        _del_value(k, "Icon")
        _del_value(k, "SubCommands")
        _del_value(k, "ExtendedSubCommandsKey")
    with winreg.CreateKey(winreg.HKEY_CURRENT_USER, path + r"\command") as k:
        _set_value(k, None, cmdline)


def _delete_tree(path):
    try:
        with winreg.OpenKey(winreg.HKEY_CURRENT_USER, path, 0,
                            winreg.KEY_ALL_ACCESS) as k:
            while True:
                try:
                    child = winreg.EnumKey(k, 0)
                except OSError:
                    break
                _delete_tree(path + "\\" + child)
        winreg.DeleteKey(winreg.HKEY_CURRENT_USER, path)
    except FileNotFoundError:
        pass


def _write_menu(pythonw):
    # 先清掉旧版层叠结构，否则残留的 shell 子键会干扰
    _delete_tree(LEGACY_KEY)

    _write_verb(
        GUI_KEY, "PDF 自动裁边（打开工具）",
        f'"{pythonw}" "{SCRIPT}" "%1"')
    _write_verb(
        QUICK_KEY, "PDF 自动裁边（一键裁边）",
        f'"{pythonw}" "{SCRIPT}" --quick "%1"')


def install():
    if not os.path.isfile(SCRIPT):
        print(f"未找到主程序：{SCRIPT}")
        return 1
    pythonw = find_pythonw()
    _write_menu(pythonw)
    _notify_shell_refresh()
    print("右键菜单已安装。")
    print("使用方法：在资源管理器里右键 PDF 文件 →「显示更多选项」（Win11）→"
          "「PDF 自动裁边（打开工具）」或「PDF 自动裁边（一键裁边）」")
    print("若菜单里看不到或仍是旧样子，重启一次资源管理器或注销重登。")
    return 0


def uninstall():
    for path in (LEGACY_KEY, GUI_KEY, QUICK_KEY):
        _delete_tree(path)
    _notify_shell_refresh()
    print("右键菜单已卸载。")
    return 0


def status():
    found = []
    for path, name in ((GUI_KEY, "打开工具"), (QUICK_KEY, "一键裁边"),
                       (LEGACY_KEY, "旧版层叠项")):
        try:
            with winreg.OpenKey(winreg.HKEY_CURRENT_USER, path) as k:
                label = winreg.QueryValueEx(k, "MUIVerb")[0]
            found.append(f"{name}：{label}")
        except FileNotFoundError:
            pass
    if found:
        print("已安装：\n  " + "\n  ".join(found))
    else:
        print("未安装右键菜单。")
    return 0


def _notify_shell_refresh():
    try:
        subprocess.run(["ie4uinit.exe", "-show"], check=False,
                       creationflags=0x08000000)
    except Exception:  # noqa: BLE001
        pass


if __name__ == "__main__":
    action = sys.argv[1].lower() if len(sys.argv) > 1 else "install"
    if action == "install":
        sys.exit(install())
    elif action == "uninstall":
        sys.exit(uninstall())
    elif action == "status":
        sys.exit(status())
    else:
        print("用法：python register_menu.py [install|uninstall|status]")
        sys.exit(2)
