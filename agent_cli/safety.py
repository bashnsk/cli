from __future__ import annotations

import re

DANGEROUS_PATTERNS: list[tuple[str, str]] = [
    (r"(^|[;&|]\s*)rm\s+", "Удаление файлов (rm)"),
    (r"(^|[;&|]\s*)dd\s+", "Низкоуровневая запись (dd)"),
    (r"(^|[;&|]\s*)mkfs(\.\w+)?\b", "Форматирование раздела (mkfs)"),
    (r"(^|[;&|]\s*)(fdisk|gdisk|parted|wipefs)\b", "Изменение таблицы разделов"),
    (r"(^|[;&|]\s*)emerge\b", "Установка или удаление пакетов Portage (emerge)"),
    (r"(^|[;&|]\s*)rc-service\s+\S+\s+(stop|restart|reload)\b", "Управление службой OpenRC"),
    (r"(^|[;&|]\s*)(reboot|poweroff|shutdown|halt)\b", "Перезагрузка или выключение"),
    (r"(^|[;&|]\s*)(chmod|chown)\s+.*-R\b", "Рекурсивная смена прав или владельца"),
    (r">\s*/dev/(sd|nvme|vd|loop)\w*", "Прямая запись в блочное устройство"),
]


def detect_danger(command: str) -> list[str]:
    reasons: list[str] = []
    for pattern, label in DANGEROUS_PATTERNS:
        if re.search(pattern, command, flags=re.IGNORECASE):
            reasons.append(label)
    return reasons
