#ifndef SimG4Core_ProcessTypeEnumerator_H
#define SimG4Core_ProcessTypeEnumerator_H

#include "G4VProcess.hh"

class ProcessTypeEnumerator {
public:
  ProcessTypeEnumerator();
  ~ProcessTypeEnumerator() = default;

  inline unsigned int processId(const G4VProcess* p) const { return (p) ? p->GetProcessSubType() : 0; }
  inline int processIdLong(const G4VProcess* p) const { return (p) ? p->GetProcessSubType() : 0; }

  std::string processG4Name(int) const;

  int processId(const std::string& name) const;
};
#endif
