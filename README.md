# binary-predictor
## CPS/1 — адаптивный коллектив прогнозистов
[Методология](https://github.com/denis-linux/methodology/blob/main/collective-predictor-selection.md), [ALG-0084](https://github.com/denis-linux/algorithm-factory/blob/main/algorithms/ALG-0084.json), [архитектура и применение](https://github.com/denis-linux/binary-predictor/blob/main/adaptive-predictor-architecture.md). Прогнозисты → координатор → проверка → память → оптимизатор. DESlib, River и Optuna — кандидаты для повторного использования. Статус: проект, не измеренное улучшение; реализация и независимый тест ожидаются.

## Evolutionary Prediction Lab — 2026-12-17
[Condorcet HTML](https://github.com/denis-linux/binary-predictor/blob/main/condorcet_lab.html): ранее сообщённый эксперимент 100000 бит, 101 искусственный прогнозист 57,739%, реальные алгоритмы 49,863%; в этом сеансе не воспроизводился. [Новый прототип](https://github.com/denis-linux/binary-predictor/blob/main/evolutionary_prediction_lab.html): генератор лаговой зависимости, XOR или IID, шум 0–50%, эволюционный поиск голосующих лагов на валидации, отдельная проверка после остановки. Потолок для известной закономерности с независимой инверсией 100*(1-q)%, IID 50%. Прототип ограничен лаговыми голосованиями, XOR может потребовать иной класс моделей. Не интегрированы DESlib, нейросети и Optuna. Браузер и численные результаты нового прототипа ещё не проверены. Следующий шаг: сравнить с известным правилом и одиночными лагами, затем расширять только при измеренном дефиците. Не подбирать по контролю.

## Generator recovery / криптоанализ — 2026-12-19
Единая точка входа для продолжения исследования бинарного генератора. Исходные данные: [nba_results_01.txt](nba_results_01.txt), 24 337 бит. Ключ пока не восстановлен; файл многократно использовался, для подтверждения нужны новые независимые данные.

| Эксперимент | Код | Результаты |
|---|---|---|
| Подстройка структуры | [CJS](adaptive_random_generator.cjs) | [JSON](adaptive_random_generator_report.json) |
| Переобучение по 5% и 25% | [CJS](walk_forward_random_generator.cjs) | [JSON](walk_forward_random_generator_report.json) |
| Поиск точек смены | — | [JSON](generator_change_scan_report.json) |
| Fixed Share, 698 экспертов | [CJS](switching_generator.cjs) | [JSON](switching_generator_report.json) |
| Периодическое переключение | [CJS](periodic_generator_recovery.cjs) | [JSON](periodic_generator_recovery_report.json) |
| Готовые научные решения | [CTS runner](benchmark_upstream_cts.py) | [Обзор](REUSE_FIRST_GENERATOR_RECOVERY.md) |
| Возобновляемый синтез программ | [CJS](open_ended_program_search.cjs) | [JSON](open_ended_program_search_report.json) |
| Точный криптоанализ Z3 / GF(2) | [Python](cryptanalysis_binary.py) | [JSON](cryptanalysis_report.json), [отчёт](EXACT_CRYPTANALYSIS_RESULTS.md) |

Запуск последнего скрипта: `python3 cryptanalysis_binary.py nba_results_01.txt` (требуется системная библиотека libz3; исторический JSON дополнительно включает отдельную проверку 20 блоков, не выполняемую этим скриптом). Дальнейшие исследования: сначала проверить ограничения и существующие решения, затем расширять классы моделей. Не считать timeout доказательством несовместимости.
