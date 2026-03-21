import 'dart:math';

import 'package:flutter/services.dart';
import 'package:tflite_flutter/tflite_flutter.dart';

class NerResult {
  const NerResult({required this.name, required this.company});

  final String? name;
  final String? company;
}

class _Prediction {
  const _Prediction(this.labelId, this.confidence);

  final int labelId;
  final double confidence;
}

class CardNerService {
  CardNerService();

  static const int _maxLen = 32;
  static const int _other = 0;
  static const int _name = 1;
  static const int _company = 2;
  static const double _threshold = 0.70;

  Interpreter? _interpreter;
  Map<String, int> _vocab = <String, int>{};
  bool _isInitialized = false;

  bool get isReady => _isInitialized && _interpreter != null;

  Future<void> initialize() async {
    if (_isInitialized) {
      return;
    }

    _vocab = await _loadVocab('appsales/assets/vocab.txt');
    final modelData = await rootBundle.load('appsales/assets/ner_model.tflite');
    final modelBytes = modelData.buffer.asUint8List(
      modelData.offsetInBytes,
      modelData.lengthInBytes,
    );
    _interpreter = Interpreter.fromBuffer(modelBytes);
    _isInitialized = true;
  }

  void dispose() {
    _interpreter?.close();
    _interpreter = null;
    _isInitialized = false;
  }

  Future<NerResult> extract(String text) async {
    if (!isReady || text.trim().isEmpty) {
      return const NerResult(name: null, company: null);
    }

    final chunks = _generateCandidateChunks(text);
    final nameCandidates = <MapEntry<String, double>>[];
    final companyCandidates = <MapEntry<String, double>>[];

    for (final chunk in chunks) {
      if (_isJunk(chunk)) {
        continue;
      }
      final prediction = _classify(chunk);
      if (prediction == null || prediction.confidence < _threshold) {
        continue;
      }

      if (prediction.labelId == _name) {
        nameCandidates.add(MapEntry(chunk, prediction.confidence));
      } else if (prediction.labelId == _company) {
        companyCandidates.add(MapEntry(chunk, prediction.confidence));
      }
    }

    final name = _pickBestCandidate(nameCandidates);
    final company = _pickBestCandidate(companyCandidates);
    if (name != null && company != null && name.toLowerCase() == company.toLowerCase()) {
      if (_maxConfidence(nameCandidates, name) >= _maxConfidence(companyCandidates, company)) {
        return NerResult(name: name, company: null);
      }
      return NerResult(name: null, company: company);
    }
    return NerResult(name: name, company: company);
  }

  _Prediction? _classify(String input) {
    final interpreter = _interpreter;
    if (interpreter == null) {
      return null;
    }

    final tokenIds = _encodeToIds(input);
    final modelInput = <List<double>>[tokenIds.map((id) => id.toDouble()).toList()];
    final modelOutput = List.generate(
      1,
      (_) => List<double>.filled(3, 0),
      growable: false,
    );

    interpreter.run(modelInput, modelOutput);

    final probs = modelOutput.first;
    var bestIndex = _other;
    var bestValue = probs[_other];
    for (var i = 1; i < probs.length; i++) {
      if (probs[i] > bestValue) {
        bestValue = probs[i];
        bestIndex = i;
      }
    }
    return _Prediction(bestIndex, bestValue);
  }

  List<int> _encodeToIds(String input) {
    final wordPieces = _tokenizeToWordPieces(input);
    final ids = <int>[101];
    for (final token in wordPieces) {
      ids.add(_vocab[token] ?? 100);
      if (ids.length >= _maxLen - 1) {
        break;
      }
    }
    ids.add(102);
    while (ids.length < _maxLen) {
      ids.add(0);
    }
    return ids;
  }

  List<String> _tokenizeToWordPieces(String input) {
    final normalized = input.toLowerCase().replaceAll(RegExp(r'[^a-z0-9 ]'), ' ');
    final words = normalized
        .split(RegExp(r'\s+'))
        .where((word) => word.isNotEmpty)
        .toList(growable: false);
    final pieces = <String>[];
    for (final word in words) {
      if (_vocab.containsKey(word)) {
        pieces.add(word);
      } else {
        pieces.add('[UNK]');
      }
    }
    return pieces;
  }

  List<String> _generateCandidateChunks(String text) {
    final lines = text
        .split('\n')
        .map((line) => line.trim())
        .where((line) => line.isNotEmpty)
        .toList();
    if (lines.length > 1) {
      return lines;
    }

    final words = text.split(RegExp(r'\s+')).where((w) => w.trim().isNotEmpty).toList();
    final chunks = <String>[...words];
    for (var i = 0; i < words.length - 1; i++) {
      chunks.add('${words[i]} ${words[i + 1]}');
    }
    for (var i = 0; i < words.length - 2; i++) {
      chunks.add('${words[i]} ${words[i + 1]} ${words[i + 2]}');
    }
    for (var i = 0; i < words.length - 3; i++) {
      chunks.add('${words[i]} ${words[i + 1]} ${words[i + 2]} ${words[i + 3]}');
    }
    return chunks;
  }

  bool _isJunk(String token) {
    final value = token.trim();
    if (value.isEmpty) {
      return true;
    }
    if (value.contains('@') ||
        value.toLowerCase().startsWith('www') ||
        value.toLowerCase().startsWith('http')) {
      return true;
    }
    final digitCount = RegExp(r'\d').allMatches(value).length;
    if (digitCount > 3) {
      return true;
    }
    return value.length <= 1;
  }

  String? _pickBestCandidate(List<MapEntry<String, double>> candidates) {
    if (candidates.isEmpty) {
      return null;
    }
    candidates.sort((a, b) => b.value.compareTo(a.value));
    final topConfidence = candidates.first.value;
    final top = candidates.where((c) => c.value >= topConfidence - 0.1).toList();
    top.sort((a, b) {
      final lenDiff = b.key.length.compareTo(a.key.length);
      if (lenDiff != 0) {
        return lenDiff;
      }
      return b.value.compareTo(a.value);
    });
    return top.first.key;
  }

  double _maxConfidence(List<MapEntry<String, double>> candidates, String text) {
    var maxConfidence = 0.0;
    for (final candidate in candidates) {
      if (candidate.key == text) {
        maxConfidence = max(maxConfidence, candidate.value);
      }
    }
    return maxConfidence;
  }

  Future<Map<String, int>> _loadVocab(String path) async {
    final vocabText = await rootBundle.loadString(path);
    final lines = vocabText.split('\n');
    final vocab = <String, int>{};
    for (var i = 0; i < lines.length; i++) {
      final token = lines[i].trim();
      if (token.isNotEmpty) {
        vocab[token] = i;
      }
    }
    return vocab;
  }
}
