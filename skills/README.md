# Скиллы проекта

Скиллы (наборы инструкций для ИИ-агента) лежат в репозитории рядом с проектом,
чтобы контекст работы не терялся вместе с машиной и был под контролем версий.

| скилл | назначение |
|---|---|
| [bpmn-autolayout-developer](bpmn-autolayout-developer/SKILL.md) | правила и контекст работы над автораскладкой BPMN (шаги 1–8) |

## Как подключить

Скилл — это каталог с `SKILL.md` (YAML-frontmatter `name` + `description` и
инструкции). Cline берёт пользовательские скиллы из `~/.cline/skills`;

```powershell
# Windows
xcopy /e /i skills\bpmn-autolayout-developer "%USERPROFILE%\.cline\skills\bpmn-autolayout-developer"

# Linux/macOS
cp -r skills/bpmn-autolayout-developer ~/.cline/skills/
```

После копирования `name` в `SKILL.md` должен совпадать с именем каталога
(`bpmn-autolayout-developer`), а `description` — не длиннее 1024 символов.
Подробности формата — в документации Cline: «Configurations → Skills».
