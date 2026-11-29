# Практическая №2. Поиск по инструкциям IT-поддержки

Вариант 3. Программа ищет подходящие места в PDF и DOCX и отвечает со ссылкой на файл, страницу или раздел. [Отчёт](отчет.md) · [Схема draw.io](architecture.drawio)

## Запуск

Открой терминал в этой папке. На Windows сначала запусти Docker Desktop. Первый запуск скачает образы и две модели Ollama. Модели занимают около 2,2 ГБ.

```powershell
docker compose up -d --build
docker compose exec ollama ollama pull bge-m3:latest
docker compose exec ollama ollama pull qwen2.5:1.5b
docker compose exec rag python rag.py index
```

В выводе `index` ожидаются 10 документов и 30 фрагментов. После замены инструкции в `documents/` повтори `index`.

```powershell
docker compose exec rag python rag.py search "Для какой заявки применяется IT-204?"
docker compose exec rag python rag.py ask "Как заказать дополнительный монитор и кто согласует заявку?"
docker compose exec -T rag python rag.py evaluate
```

В `search` первым должен быть `equipment.pdf`, с. 1. В `ask` сверяются раздел портала и должность согласующего на этой странице. `evaluate` сравнивает три режима поиска на 17 вопросах. Пример выводов — в [проверка.txt](проверка.txt).

## Для сдачи

```powershell
docker ps --filter "label=com.docker.compose.project=practical2-rag"
```

Впиши в `отчет.md` ФИО как в VK Education и вставь фактический вывод этой команды. При проблеме с запуском укажи, на какой команде и с каким сообщением он остановился. Выложи содержимое папки на GitHub и приложи ссылку к ДЗ семинара 6.
